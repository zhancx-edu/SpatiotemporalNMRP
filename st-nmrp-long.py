"""
Train and evaluate the Spatio-Temporal Neural Modulated Renewal Process
(ST-NMRP) model on earthquake catalogs.

This implementation is adapted from and builds upon the following works:

1. T. Omi, N. Ueda, and K. Aihara,
   "Fully neural network based model for general temporal point processes",
   NeurIPS 32 (2019).
   https://github.com/omitakahiro/NeuralNetworkPointProcess

2. Samuel Stockman, Daniel J. Lawson, and Maximilian J. Werner,
   Earth's Future, 11(9), e2023EF003777 (2023).
   https://github.com/ss15859/Neural-Point-Process

3. EarthquakeNPP benchmark datasets,
   arXiv:2410.08226 (2024).
   https://github.com/ss15859/EarthquakeNPP
"""

import logging
import os
import sys
import time

# Configure TensorFlow before importing it.
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import pandas as pd
import tensorflow as tf

tf.compat.v1.experimental.output_all_intermediates(True)

import tensorflow.keras as keras
from tensorflow.keras import layers
from tensorflow.keras import backend as K
from tensorflow.keras.models import Model

tf.compat.v1.disable_eager_execution()

import logging
# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def process_data(
    num4time,
    num4space,
    times,
    mags,
    locs_x,
    locs_y,
    target_idx,
    seed=0,
):
    """
    Prepare temporal and spatial history inputs for the ST-NMRP model.

    Parameters
    ----------
    num4time : int
        Number of historical events used by the temporal branch.
    num4space : int
        Maximum number of historical events used by the spatial branch
        (i.e., the width of the spatial history matrix).
    times : 1D np.ndarray
        Event times for the full catalog starting from the auxiliary period.
    mags : 1D np.ndarray
        Event magnitudes for the full catalog.
    locs_x : 1D np.ndarray
        x-coordinates of events in the full catalog.
    locs_y : 1D np.ndarray
        y-coordinates of events in the full catalog.
    target_idx : 1D np.ndarray of int
        Absolute indices of the target events in the full catalog.
    seed : int, optional
        Random seed used to generate padding values. The same seed can be
        used across training, validation, and testing for reproducibility.

    Returns
    -------
    elapsed_time : np.ndarray, shape (N, 1, 1)
        Time interval between each target event and its immediately
        preceding event.
    dt4t : np.ndarray, shape (N, num4time, 1)
        Inter-event times of historical events used by the temporal branch.
    m4t : np.ndarray, shape (N, num4time, 1)
        Magnitudes of historical events used by the temporal branch.
    current_dist : np.ndarray, shape (N, num4space, 1)
        Spatial distances from each target event to its historical events.
    dt4r : np.ndarray, shape (N, num4space, 1)
        Time elapsed from each historical event to the corresponding
        target event in the spatial branch.
    m4r : np.ndarray, shape (N, num4space, 1)
        Magnitudes of historical events used by the spatial branch.
    mask4r : np.ndarray, shape (N, num4space, 1)
        Mask for the spatial history, where 1 indicates a valid historical
        event and 0 indicates a padded entry.
    """
    rng = np.random.default_rng(seed)

    times = np.asarray(times, dtype=np.float64)
    mags = np.asarray(mags, dtype=np.float64)
    locs_x = np.asarray(locs_x, dtype=np.float64)
    locs_y = np.asarray(locs_y, dtype=np.float64)
    target_idx = np.asarray(target_idx, dtype=np.int64)

    N = target_idx.shape[0]

    assert N > 0, "target_idx must not be empty."

    # The temporal branch requires at least `num4time + 1` preceding events
    # for each target event. This condition should normally be satisfied
    # because all target events occur after the auxiliary period.
    assert int(target_idx.min()) >= num4time + 1, (
        f"The first target event occurs too early "
        f"(min target_idx={int(target_idx.min())}). "
        f"At least {num4time + 1} preceding events are required."
    )

    # -------------------------------------------------------------------------
    # Temporal branch
    # -------------------------------------------------------------------------
    # The temporal branch uses a fixed-length history and therefore does not
    # require padding or masking.
    #
    # For target event j, the historical events are:
    #
    #     [j - num4time, ..., j - 1]
    #
    # Each historical event k is associated with its own inter-event time:
    #
    #     t[k] - t[k - 1]
    # -------------------------------------------------------------------------

    offs_t = np.arange(-num4time, 0)[None, :]
    hist_idx_t = target_idx[:, None] + offs_t

    # Magnitudes of historical events.
    m4t = mags[hist_idx_t]

    # Inter-event times associated with historical events.
    dt4t = times[hist_idx_t] - times[hist_idx_t - 1]

    # Avoid log(0) during subsequent logarithmic transformation.
    dt4t = np.maximum(dt4t, 1e-6)

    # Time interval between the target event and its immediately preceding event.
    elapsed_time = times[target_idx] - times[target_idx - 1]
    elapsed_time = np.maximum(
        elapsed_time,
        1e-6,
    ).reshape(N, 1, 1)

    # -------------------------------------------------------------------------
    # Spatial branch
    # -------------------------------------------------------------------------
    # The spatial branch may contain a variable number of historical events.
    # Histories are therefore right-aligned in a fixed-width matrix, with
    # unavailable entries padded on the left.
    #
    # For column p (0, ..., num4space - 1), the corresponding catalog index is:
    #
    #     original_index = j - num4space + p
    #
    # Thus:
    #
    #     p = num4space - 1  ->  original_index = j - 1
    #
    # so the most recent historical event is placed in the rightmost column.
    # Entries with original_index < 0 are treated as padding.
    # -------------------------------------------------------------------------

    col = np.arange(num4space)[None, :]
    orig_idx = target_idx[:, None] - num4space + col

    # True indicates a valid historical event; False indicates padding.
    mask = orig_idx >= 0

    # Replace negative indices with zero to ensure safe array indexing.
    # Values at padded positions are overwritten below.
    safe_idx = np.where(mask, orig_idx, 0)

    # Retrieve historical event information.
    hist_t = times[safe_idx].copy()
    hist_m = mags[safe_idx].copy()
    hist_x = locs_x[safe_idx].copy()
    hist_y = locs_y[safe_idx].copy()

    # -------------------------------------------------------------------------
    # Padding
    # -------------------------------------------------------------------------
    # Random positive values are assigned only to padded positions.
    # These entries are subsequently ignored by the spatial mask.
    # Positive values are used to avoid invalid logarithmic transformations.
    # -------------------------------------------------------------------------

    pad_pos = ~mask
    n_pad = int(pad_pos.sum())

    hist_t[pad_pos] = rng.uniform(
        1.0,
        2.0,
        size=n_pad,
    )
    hist_m[pad_pos] = rng.uniform(
        1.0,
        2.0,
        size=n_pad,
    )
    hist_x[pad_pos] = rng.uniform(
        0.0,
        1.0,
        size=n_pad,
    )
    hist_y[pad_pos] = rng.uniform(
        0.0,
        1.0,
        size=n_pad,
    )

    # -------------------------------------------------------------------------
    # Target event information
    # -------------------------------------------------------------------------

    cur_t = times[target_idx][:, None]
    cur_x = locs_x[target_idx][:, None]
    cur_y = locs_y[target_idx][:, None]

    # Euclidean distance between each target event and its historical events.
    dis_xy = np.sqrt(
        (cur_x - hist_x) ** 2
        + (cur_y - hist_y) ** 2
    )

    # Time elapsed between each historical event and the target event.
    dis_ct = cur_t - hist_t

    # Avoid log(0) during subsequent logarithmic transformation.
    dis_ct = np.maximum(dis_ct, 1e-6)

    # Add the final singleton dimension expected by the neural network.
    current_dist = dis_xy[:, :, None]
    dt4r = dis_ct[:, :, None]
    m4r = hist_m[:, :, None]
    mask4r = mask.astype(np.float32)[:, :, None]

    return (
        elapsed_time.astype(np.float32),
        dt4t[:, :, None].astype(np.float32),
        m4t[:, :, None].astype(np.float32),
        current_dist.astype(np.float32),
        dt4r.astype(np.float32),
        m4r.astype(np.float32),
        mask4r,
    )

class NPP:

    def __init__(self, mod_type, num4time, num4space, size_rnn, size_nn, size_layer_chfn):

        self.mod_type = mod_type
        self.num4time = num4time
        self.num4space = num4space
        self.size_rnn = size_rnn
        self.size_nn = size_nn
        self.size_layer_chfn = size_layer_chfn

    # ------------------------------------------------------------------
    # Build history windows from the full catalog for all data splits; only target_idx differs.
    # Pass the full time, magnitude, and location arrays; target_idx contains absolute indices for each split.
    # Use the same seed for all splits. Random padding is masked; the seed only ensures reproducibility.
    # ------------------------------------------------------------------
    def set_train_data(self, times, mags, loc_x, loc_y, target_idx):
        (self.input_CHFN_train, self.input_RNN_times_train, self.input_RNN_mags_train,
         self.input_CDFN_train, self.input_MNN_times_train, self.input_MNN_mags_train,
         self.mask4r_train) = process_data(self.num4time, self.num4space,
                                           times, mags, loc_x, loc_y, target_idx, seed=0)
        return self

    def set_val_data(self, times, mags, loc_x, loc_y, target_idx):
        (self.input_CHFN_val, self.input_RNN_times_val, self.input_RNN_mags_val,
         self.input_CDFN_val, self.input_MNN_times_val, self.input_MNN_mags_val,
         self.mask4r_val) = process_data(self.num4time, self.num4space,
                                         times, mags, loc_x, loc_y, target_idx, seed=0)
        return self

    def set_test_data(self, times, mags, loc_x, loc_y, target_idx):
        (self.input_CHFN_test, self.input_RNN_times_test, self.input_RNN_mags_test,
         self.input_CDFN_test, self.input_MNN_times_test, self.input_MNN_mags_test,
         self.mask4r_test) = process_data(self.num4time, self.num4space,
                                          times, mags, loc_x, loc_y, target_idx, seed=0)
        return self

    def set_model(self, lam, batch_size=None, stateful=False):

        # Non-negative weight initialization
        def abs_glorot_uniform(shape, dtype=None, partition_info=None):
            return K.abs(keras.initializers.glorot_uniform(seed=None)(shape, dtype=dtype))

        ## Inputs
        elapsed_time = layers.Input(shape=(1, 1), batch_size=batch_size)            # CHFN: elapsed time since the previous event
        current_dist = layers.Input(shape=(self.num4space, 1), batch_size=batch_size)

        dt4t = layers.Input(shape=(self.num4time, 1), batch_size=batch_size)
        m4t = layers.Input(shape=(self.num4time, 1), batch_size=batch_size)
        dt4r = layers.Input(shape=(self.num4space, 1), batch_size=batch_size)
        m4r = layers.Input(shape=(self.num4space, 1), batch_size=batch_size)
        mask4r = layers.Input(shape=(self.num4space, 1), batch_size=batch_size)     # 1 = valid event, 0 = padding

        # Compute normalization statistics from valid training samples only to avoid padding contamination and data leakage.
        mu_dt4t = np.log(self.input_RNN_times_train).mean()
        sigma_dt4t = np.log(self.input_RNN_times_train).std()

        mu_m = np.log(self.input_RNN_mags_train).mean()
        sigma_m = np.log(self.input_RNN_mags_train).std()

        valid = self.mask4r_train > 0.5
        valid_dt4r = self.input_MNN_times_train[valid]
        mu_dt4r = np.log(valid_dt4r).mean()
        sigma_dt4r = np.log(valid_dt4r).std()

        # Log transform and standardization
        dt4t_nmlz = layers.Lambda(lambda x: (K.log(x) - mu_dt4t) / sigma_dt4t)(dt4t)
        m4t_nmlz = layers.Lambda(lambda x: (K.log(x) - mu_m) / sigma_m)(m4t)

        dt4r_nmlz = layers.Lambda(lambda x: (K.log(x) - mu_dt4r) / sigma_dt4r)(dt4r)
        m4r_nmlz = layers.Lambda(lambda x: (K.log(x) - mu_m) / sigma_m)(m4r)

        # Temporal monotonic network
        hidden_time = layers.Dense(self.size_nn, activation="tanh", use_bias=False,
                                   kernel_initializer=abs_glorot_uniform,
                                   kernel_constraint=keras.constraints.NonNeg())(elapsed_time)
        for i in range(self.size_layer_chfn - 1):
            hidden_time = layers.Dense(self.size_nn, activation="tanh", use_bias=False,
                                       kernel_initializer=abs_glorot_uniform,
                                       kernel_constraint=keras.constraints.NonNeg())(hidden_time)

        # Spatial monotonic network
        hidden_space = layers.Dense(self.size_nn, activation="tanh", use_bias=False,
                                    kernel_initializer=abs_glorot_uniform,
                                    kernel_constraint=keras.constraints.NonNeg())(current_dist)
        # for i in range(self.size_layer_chfn - 1):
        #     hidden_space = layers.Dense(1, activation="tanh", use_bias=False,
        #                                 kernel_initializer=abs_glorot_uniform,
        #                                 kernel_constraint=keras.constraints.NonNeg())(hidden_space)
        for i in range(self.size_layer_chfn - 1):
            hidden_space = layers.Dense(self.size_nn, activation="tanh", use_bias=False,
                                        kernel_initializer=abs_glorot_uniform,
                                        kernel_constraint=keras.constraints.NonNeg())(hidden_space)
            
        # Spatial PDF computation
        cdf_r = layers.Dense(1, activation="tanh", use_bias=False,
                             kernel_initializer=abs_glorot_uniform,
                             kernel_constraint=keras.constraints.NonNeg())(hidden_space)
        d_v_r = K.gradients(cdf_r, current_dist)[0]
        pdf_r = layers.Multiply()([d_v_r, 1.0 / (2 * 3.1415926 * (current_dist + 1e-10))])

        # Temporal modulation (RNN)
        hi4t_nmlz = layers.Concatenate(axis=2)([dt4t_nmlz, m4t_nmlz])
        output_rnn_time = layers.LSTM(self.size_rnn, activation="tanh", stateful=stateful)(hi4t_nmlz)
        hidden_rnn_time = layers.Dense(self.size_nn, activation="softplus")(output_rnn_time)
        hidden_total_time = layers.Multiply()([hidden_time, hidden_rnn_time])

        # Spatial modulation
        # Masked softmax: padded positions receive a large negative logit and therefore near-zero weight.
        def masked_softmax(args):
            logits, m = args
            logits = logits + (m - 1.0) * 1e9
            return K.softmax(logits, axis=1)

        if self.mod_type == "U":

            # Uniform weighting: average the radial PDF over valid historical events.
            hidden_nn_space = tf.ones_like(pdf_r)
            hidden_nn_space_softmax = layers.Lambda(
                lambda m: m / (K.sum(m, axis=1, keepdims=True) + 1e-10))(mask4r)
            pdf_r_masked = layers.Multiply()([pdf_r, mask4r])
            pdf_r_weighted = layers.Lambda(
                lambda x: tf.reduce_sum(x[0], axis=1) / (tf.reduce_sum(x[1], axis=1) + 1e-10)
            )([pdf_r_masked, mask4r])

        elif self.mod_type == "T":

            hi4r_nmlz = dt4r_nmlz
            output_nn_space = layers.Dense(self.size_nn, activation="tanh")(hi4r_nmlz)
            for i in range(self.size_layer_chfn - 1):
                output_nn_space = layers.Dense(self.size_nn, activation="tanh")(output_nn_space)

            hidden_nn_space = layers.Dense(1, activation="softplus")(output_nn_space)
            hidden_nn_space_softmax = layers.Lambda(masked_softmax)([hidden_nn_space, mask4r])

            pdf_r_softmax = layers.Multiply()([pdf_r, hidden_nn_space_softmax])
            pdf_r_weighted = layers.Lambda(lambda x: tf.reduce_sum(x, axis=1))(pdf_r_softmax)

        elif self.mod_type == "M":

            hi4r_nmlz = m4r_nmlz
            output_nn_space = layers.Dense(self.size_nn, activation="tanh")(hi4r_nmlz)
            for i in range(self.size_layer_chfn - 1):
                output_nn_space = layers.Dense(self.size_nn, activation="tanh")(output_nn_space)

            hidden_nn_space = layers.Dense(1, activation="softplus")(output_nn_space)
            hidden_nn_space_softmax = layers.Lambda(masked_softmax)([hidden_nn_space, mask4r])

            pdf_r_softmax = layers.Multiply()([pdf_r, hidden_nn_space_softmax])
            pdf_r_weighted = layers.Lambda(lambda x: tf.reduce_sum(x, axis=1))(pdf_r_softmax)

        elif self.mod_type == "J":

            output_nn_space_t = layers.Dense(self.size_nn, activation="tanh")(dt4r_nmlz)
            for i in range(self.size_layer_chfn - 1):
                output_nn_space_t = layers.Dense(self.size_nn, activation="tanh")(output_nn_space_t)

            output_nn_space_m = layers.Dense(self.size_nn, activation="tanh")(m4r_nmlz)
            for i in range(self.size_layer_chfn - 1):
                output_nn_space_m = layers.Dense(self.size_nn, activation="tanh")(output_nn_space_m)

            output_nn_space = layers.Add()([output_nn_space_t, output_nn_space_m])

            hidden_nn_space = layers.Dense(1, activation="softplus")(output_nn_space)
            hidden_nn_space_softmax = layers.Lambda(masked_softmax)([hidden_nn_space, mask4r])

            pdf_r_softmax = layers.Multiply()([pdf_r, hidden_nn_space_softmax])
            pdf_r_weighted = layers.Lambda(lambda x: tf.reduce_sum(x, axis=1))(pdf_r_softmax)

        # Spatial modulation

        Int_l = layers.Dense(1, activation='softplus', kernel_initializer=abs_glorot_uniform,
                             kernel_constraint=keras.constraints.NonNeg())(hidden_total_time)  # cumulative hazard
        l = K.gradients(Int_l, elapsed_time)[0]  # hazard function

        self.model = Model(
            inputs=[elapsed_time, dt4t, m4t, current_dist, dt4r, m4r, mask4r],
            outputs=[l, Int_l, pdf_r_weighted, pdf_r, cdf_r, hidden_nn_space_softmax, hidden_nn_space])

        epsilon = K.constant(1e-10, dtype="float32")

        # Negative log-likelihood loss
        self.model.add_loss(-K.mean(K.log(epsilon + l) - Int_l + K.log(pdf_r_weighted + epsilon)))

        return self

    def compile(self, lr=0.01):
        optimizer = tf.compat.v1.train.AdamOptimizer(learning_rate=lr)
        self.model.compile(optimizer=optimizer)
        return self

    def save_weights(self, path):
        self.model.save_weights(path)
        return self

    def load_weights(self, path):
        tf.compat.v1.logging.set_verbosity(tf.compat.v1.logging.ERROR)
        self.model.load_weights(path)
        return self

    def summary(self):
        return self.model.summary()

    def fit_eval(self, epochs=100, batch_size=256):

        es = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)

        history = self.model.fit(
            [self.input_CHFN_train, self.input_RNN_times_train, self.input_RNN_mags_train,
             self.input_CDFN_train, self.input_MNN_times_train, self.input_MNN_mags_train,
             self.mask4r_train],
            epochs=epochs, batch_size=batch_size,
            validation_data=(
                [self.input_CHFN_val, self.input_RNN_times_val, self.input_RNN_mags_val,
                 self.input_CDFN_val, self.input_MNN_times_val, self.input_MNN_mags_val,
                 self.mask4r_val], []),
            callbacks=[es], shuffle=True)

        return self

    def eval_train(self, batch_size=512):

        [self.lam_train, self.Int_lam_train, self.pdf_w_train, self.pdf_train, self.cdf_train,
         self.space_softmax_train, self.space_out_train] = self.model.predict(
            [self.input_CHFN_train, self.input_RNN_times_train, self.input_RNN_mags_train,
             self.input_CDFN_train, self.input_MNN_times_train, self.input_MNN_mags_train,
             self.mask4r_train], batch_size=batch_size)

        self.LL_t_train = np.log(self.lam_train.flatten() + 1e-10) - self.Int_lam_train.flatten()
        self.LL_t_average_train = np.mean(self.LL_t_train)

        self.LL_s_train = np.log(self.pdf_w_train.flatten() + 1e-10)
        self.LL_s_average_train = np.mean(self.LL_s_train)

        self.LL_ts_train = self.LL_t_train.flatten() + self.LL_s_train.flatten()
        self.LL_ts_average_train = np.mean(self.LL_ts_train)

        return self

    def eval_val(self, batch_size=512):

        [self.lam_val, self.Int_lam_val, self.pdf_w_val, self.pdf_val, self.cdf_val,
         self.space_softmax_val, self.space_out_val] = self.model.predict(
            [self.input_CHFN_val, self.input_RNN_times_val, self.input_RNN_mags_val,
             self.input_CDFN_val, self.input_MNN_times_val, self.input_MNN_mags_val,
             self.mask4r_val], batch_size=batch_size)

        self.LL_t_val = np.log(self.lam_val.flatten() + 1e-10) - self.Int_lam_val.flatten()
        self.LL_t_average_val = np.mean(self.LL_t_val)

        self.LL_s_val = np.log(self.pdf_w_val.flatten() + 1e-10)
        self.LL_s_average_val = np.mean(self.LL_s_val)

        self.LL_ts_val = self.LL_t_val.flatten() + self.LL_s_val.flatten()
        self.LL_ts_average_val = np.mean(self.LL_ts_val)

        return self

    def eval_test(self, batch_size=512):

        [self.lam_test, self.Int_lam_test, self.pdf_w_test, self.pdf_test, self.cdf_test,
         self.space_softmax_test, self.space_out_test] = self.model.predict(
            [self.input_CHFN_test, self.input_RNN_times_test, self.input_RNN_mags_test,
             self.input_CDFN_test, self.input_MNN_times_test, self.input_MNN_mags_test,
             self.mask4r_test], batch_size=batch_size)

        self.LL_t_test = np.log(self.lam_test.flatten() + 1e-10) - self.Int_lam_test.flatten()
        self.LL_t_average_test = np.mean(self.LL_t_test)

        self.LL_s_test = np.log(self.pdf_w_test.flatten() + 1e-10)
        self.LL_s_average_test = np.mean(self.LL_s_test)

        self.LL_ts_test = self.LL_t_test.flatten() + self.LL_s_test.flatten()
        self.LL_ts_average_test = np.mean(self.LL_ts_test)

        return self



# =============================================================================
# Main experiment
# =============================================================================

def main():
    """Run ST-NMRP training, evaluation, and result export."""

    # -------------------------------------------------------------------------
    # Parse command-line arguments
    # -------------------------------------------------------------------------

    if len(sys.argv) < 3:
        print(
            "Usage: python st_nmrp.py "
            "[dataset_id] [input_type] [hist_len (optional)]"
        )
        print("Example: python st_nmrp.py SaltonSea T 20000")
        sys.exit(1)

    dataset_id = sys.argv[1]
    input_type = sys.argv[2]

    # Optional spatial history length.
    # If omitted, all preceding events in the available catalog are used.
    scan_hist_len = int(sys.argv[3]) if len(sys.argv) > 3 else None

    print(
        f"Running experiment: "
        f"dataset={dataset_id}, input_type={input_type}"
    )

    # -------------------------------------------------------------------------
    # Dataset configuration
    # -------------------------------------------------------------------------

    if dataset_id == "SaltonSea":
        raw_catalog = pd.read_csv(
            "./Datasets/QTM/SaltonSea_catalog.csv"
        )

        auxiliary_start = (
            pd.Timestamp("2008-01-01 00:00:00").timestamp() / 86400
        )
        training_start = (
            pd.Timestamp("2009-01-01 00:00:00").timestamp() / 86400
        )
        validation_start = (
            pd.Timestamp("2014-01-01 00:00:00").timestamp() / 86400
        )
        testing_start = (
            pd.Timestamp("2016-01-01 00:00:00").timestamp() / 86400
        )
        testing_end = (
            pd.Timestamp("2018-01-01 00:00:00").timestamp() / 86400
        )

    elif dataset_id == "SanJac":
        raw_catalog = pd.read_csv(
            "./Datasets/QTM/SanJac_catalog.csv"
        )

        auxiliary_start = (
            pd.Timestamp("2008-01-01 00:00:00").timestamp() / 86400
        )
        training_start = (
            pd.Timestamp("2009-01-01 00:00:00").timestamp() / 86400
        )
        validation_start = (
            pd.Timestamp("2014-01-01 00:00:00").timestamp() / 86400
        )
        testing_start = (
            pd.Timestamp("2016-01-01 00:00:00").timestamp() / 86400
        )
        testing_end = (
            pd.Timestamp("2018-01-01 00:00:00").timestamp() / 86400
        )

    elif dataset_id == "WHITE":
        raw_catalog = pd.read_csv(
            "./Datasets/WHITE/WHITE_catalog.csv"
        )

        auxiliary_start = (
            pd.Timestamp("2008-01-01 00:00:00").timestamp() / 86400
        )
        training_start = (
            pd.Timestamp("2009-01-01 00:00:00").timestamp() / 86400
        )
        validation_start = (
            pd.Timestamp("2014-01-01 00:00:00").timestamp() / 86400
        )
        testing_start = (
            pd.Timestamp("2017-01-01 00:00:00").timestamp() / 86400
        )
        testing_end = (
            pd.Timestamp("2021-01-01 00:00:00").timestamp() / 86400
        )

    else:
        print(f"Error: unknown dataset_id '{dataset_id}'")
        sys.exit(1)

    # -------------------------------------------------------------------------
    # Count events in each data split
    # -------------------------------------------------------------------------

    auxiliary_num = len(
        raw_catalog[
            (raw_catalog["time_days"] >= auxiliary_start)
            & (raw_catalog["time_days"] < training_start)
        ]
    )

    training_num = len(
        raw_catalog[
            (raw_catalog["time_days"] >= training_start)
            & (raw_catalog["time_days"] < validation_start)
        ]
    )

    validation_num = len(
        raw_catalog[
            (raw_catalog["time_days"] >= validation_start)
            & (raw_catalog["time_days"] < testing_start)
        ]
    )

    testing_num = len(
        raw_catalog[
            (raw_catalog["time_days"] >= testing_start)
            & (raw_catalog["time_days"] <= testing_end)
        ]
    )

    print(
        f"Dataset: {dataset_id} | "
        f"Auxiliary: {auxiliary_num} | "
        f"Train: {training_num} | "
        f"Validation: {validation_num} | "
        f"Test: {testing_num}"
    )

    # -------------------------------------------------------------------------
    # Configure temporal and spatial history lengths
    # -------------------------------------------------------------------------

    # Temporal branch uses the previous 49 events.
    num4t = 50 - 1

    # Spatial branch uses either:
    #   1. the user-specified history length, or
    #   2. all available preceding events.
    total_num = (
        auxiliary_num
        + training_num
        + validation_num
        + testing_num
    )

    if scan_hist_len is None:
        num4s = total_num - 1
    else:
        num4s = min(scan_hist_len, total_num - 1)

    print(
        f"Temporal history: {num4t} | "
        f"Total events: {total_num} | "
        f"Requested spatial history: {scan_hist_len} | "
        f"Spatial history used: {num4s}"
    )

    # -------------------------------------------------------------------------
    # Estimate memory usage for spatial tensors
    # -------------------------------------------------------------------------

    # Assumes float32 storage: 4 bytes per element.
    train_gb = training_num * num4s * 4 / 1024**3
    val_gb = validation_num * num4s * 4 / 1024**3
    test_gb = testing_num * num4s * 4 / 1024**3
    total_gb = train_gb + val_gb + test_gb

    print("Estimated spatial tensor memory usage:")
    print(
        f"  Train:      {training_num} x {num4s} "
        f"= {train_gb:.2f} GB"
    )
    print(
        f"  Validation: {validation_num} x {num4s} "
        f"= {val_gb:.2f} GB"
    )
    print(
        f"  Test:       {testing_num} x {num4s} "
        f"= {test_gb:.2f} GB"
    )
    print(f"  Total:      {total_gb:.2f} GB")

    # -------------------------------------------------------------------------
    # Construct the full catalog used as the historical event pool
    # -------------------------------------------------------------------------

    # Retain all events from the beginning of the auxiliary period onward.
    cat = raw_catalog[
        raw_catalog["time_days"] >= auxiliary_start
    ].copy()

    cat = (
        cat.sort_values("time_days")
        .reset_index(drop=True)
    )

    t_all = cat["time_days"].values.astype(np.float64)
    m_all = cat["magnitude"].values.astype(np.float64)
    x_all = cat["x"].values.astype(np.float64)
    y_all = cat["y"].values.astype(np.float64)

    # -------------------------------------------------------------------------
    # Identify target events using their absolute catalog indices
    # -------------------------------------------------------------------------

    train_targets = np.where(
        (t_all >= training_start)
        & (t_all < validation_start)
    )[0]

    val_targets = np.where(
        (t_all >= validation_start)
        & (t_all < testing_start)
    )[0]

    test_targets = np.where(
        (t_all >= testing_start)
        & (t_all <= testing_end)
    )[0]

    print(
        f"Target events | "
        f"Train: {len(train_targets)} | "
        f"Validation: {len(val_targets)} | "
        f"Test: {len(test_targets)}"
    )

    # Ensure that every training target has sufficient temporal history.
    assert int(train_targets.min()) >= num4t + 1, (
        "The first training target occurs too early in the catalog: "
        f"index={int(train_targets.min())}. "
        f"At least {num4t + 1} preceding events are required."
    )

    # -------------------------------------------------------------------------
    # Model configuration
    # -------------------------------------------------------------------------

    num_nn = 8
    num_layer = 5

    print("Initializing and training ST-NMRP...")

    start_time = time.time()

    npp = (
        NPP(
            mod_type=input_type,
            num4time=num4t,
            num4space=num4s,
            size_rnn=64,
            size_nn=num_nn,
            size_layer_chfn=num_layer,
        )
        .set_train_data(
            t_all,
            m_all,
            x_all,
            y_all,
            train_targets,
        )
        .set_val_data(
            t_all,
            m_all,
            x_all,
            y_all,
            val_targets,
        )
        .set_test_data(
            t_all,
            m_all,
            x_all,
            y_all,
            test_targets,
        )
        .set_model(0)
        .compile(lr=1e-3)
        .fit_eval(
            epochs=1000,
            batch_size=256,
        )
        .eval_train()
        .eval_val()
        .eval_test()
    )

    elapsed_min = (time.time() - start_time) / 60
    run_timestamp = pd.Timestamp.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    print(f"Total runtime: {elapsed_min:.1f} minutes")

    # -------------------------------------------------------------------------
    # Report test log-likelihoods
    # -------------------------------------------------------------------------

    print("\n--- Test Results ---")
    print(
        f"Temporal log-likelihood: "
        f"{npp.LL_t_average_test}"
    )
    print(
        f"Spatial log-likelihood: "
        f"{npp.LL_s_average_test}"
    )
    print(
        f"Total log-likelihood: "
        f"{npp.LL_ts_average_test}"
    )

    # -------------------------------------------------------------------------
    # Append experiment summary to log file
    # -------------------------------------------------------------------------

    target_dir = (
        "logs"
    )
    os.makedirs(target_dir, exist_ok=True)

    log_filename = os.path.join(
        target_dir,
        "ll_mnrp.log"
    )

    with open(
        log_filename,
        "a",
        encoding="utf-8",
    ) as log_file:
        log_file.write(
            f"{dataset_id}, "
            f"{input_type}, "
            f"{num4s}, "
            f"{num_nn}, "
            f"{num_layer}, "
            f"{npp.LL_ts_average_train}, "
            f"{npp.LL_t_average_train}, "
            f"{npp.LL_s_average_train}, "
            f"{npp.LL_ts_average_val}, "
            f"{npp.LL_t_average_val}, "
            f"{npp.LL_s_average_val}, "
            f"{npp.LL_ts_average_test}, "
            f"{npp.LL_t_average_test}, "
            f"{npp.LL_s_average_test}, "
            f"{run_timestamp}, "
            f"{elapsed_min:.1f}\n"
        )

    print(f"Experiment summary appended to: {log_filename}")

    # -------------------------------------------------------------------------
    # Export event-level log-likelihoods
    # -------------------------------------------------------------------------

    # During history-length scanning, event-level CSV export can optionally
    # be disabled to avoid repeatedly overwriting output files.
    #
    # if scan_hist_len is not None:
    #     sys.exit(0)

    # The target indices correspond directly to rows in `cat`.
    results_catalog = cat.copy()

    results_catalog["step"] = None

    results_catalog.loc[
        train_targets,
        "step",
    ] = "train"

    results_catalog.loc[
        val_targets,
        "step",
    ] = "val"

    results_catalog.loc[
        test_targets,
        "step",
    ] = "test"

    result_sets = [
        (
            train_targets,
            npp.LL_t_train,
            npp.LL_s_train,
            npp.LL_ts_train,
        ),
        (
            val_targets,
            npp.LL_t_val,
            npp.LL_s_val,
            npp.LL_ts_val,
        ),
        (
            test_targets,
            npp.LL_t_test,
            npp.LL_s_test,
            npp.LL_ts_test,
        ),
    ]

    for targets, logli_t, logli_s, logli_ts in result_sets:
        results_catalog.loc[
            targets,
            "logli_t",
        ] = logli_t.flatten()

        results_catalog.loc[
            targets,
            "logli_s",
        ] = logli_s.flatten()

        results_catalog.loc[
            targets,
            "logli_ts",
        ] = logli_ts.flatten()

    # -------------------------------------------------------------------------
    # Save event-level results
    # -------------------------------------------------------------------------

    output_path = (
        f"csv/"
        f"{dataset_id}_ST-NMRP-J.csv"
    )

    try:
        results_catalog.to_csv(
            output_path,
            index=False,
            encoding="utf-8",
        )
        logger.info(
            "Results saved to %s",
            output_path,
        )

    except IOError as exc:
        logger.error(
            "Failed to save CSV file: %s",
            exc,
        )


if __name__ == "__main__":
    main()