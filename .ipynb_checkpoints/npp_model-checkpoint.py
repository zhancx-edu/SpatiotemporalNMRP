# npp_model.py

import tensorflow as tf
tf.compat.v1.experimental.output_all_intermediates(True)

import tensorflow.keras as keras
from tensorflow.keras import layers
from tensorflow.keras import backend as K
from tensorflow.keras.models import Model
from tensorflow.keras import regularizers
import numpy as np

# 从数据处理文件导入函数
from data_processing import process_data

tf.compat.v1.disable_eager_execution()


class NPP():
    
    def __init__(self, mod_type, time_step, num4time, num4space, size_rnn, size_nn, size_layer_chfn):

        self.mod_type = mod_type
        self.time_step = time_step
        self.num4time = num4time
        self.num4space = num4space
        self.size_rnn = size_rnn
        self.size_nn = size_nn
        self.size_layer_chfn = size_layer_chfn 
      
        
    def set_train_data(self, times, mags, loc_x, loc_y):
        
        self.input_CHFN_train, self.input_RNN_times_train, self.input_RNN_mags_train, self.input_CDFN_train, self.input_MNN_times_train, self.input_MNN_mags_train = process_data(self.time_step, self.num4time, self.num4space, times, mags, loc_x, loc_y)
        
        return self


    def set_val_data(self, times, mags, loc_x, loc_y):
        
        self.input_CHFN_val, self.input_RNN_times_val, self.input_RNN_mags_val, self.input_CDFN_val, self.input_MNN_times_val, self.input_MNN_mags_val = process_data(self.time_step, self.num4time, self.num4space, times, mags, loc_x, loc_y)
        
        return self
    
    
    def set_test_data(self, times, mags, loc_x, loc_y):
        
        self.input_CHFN_test, self.input_RNN_times_test, self.input_RNN_mags_test, self.input_CDFN_test, self.input_MNN_times_test, self.input_MNN_mags_test = process_data(self.time_step, self.num4time, self.num4space, times, mags, loc_x, loc_y)
        
        return self


    def set_model(self, lam, batch_size = None, stateful=False):

        ## kernel initializer for positive weights
        def abs_glorot_uniform(shape, dtype=None, partition_info=None): 
            return K.abs(keras.initializers.glorot_uniform(seed=None)(shape,dtype=dtype))      

        ## Inputs 
        elapsed_time = layers.Input(shape=(1, 1),batch_size=batch_size) # input to cumulative hazard function network (the elapsed time from the most recent event)
        current_dist = layers.Input(shape=(self.num4space, 1),batch_size=batch_size)

        dt4t = layers.Input(shape=(self.num4time, 1),batch_size=batch_size)
        m4t = layers.Input(shape=(self.num4time, 1),batch_size=batch_size)
        dt4r = layers.Input(shape=(self.num4space, 1),batch_size=batch_size)
        m4r = layers.Input(shape=(self.num4space, 1),batch_size=batch_size)

        cur_f4r = layers.Input(shape=(1, 1),batch_size=batch_size)
        
        mu_dt4t = np.log(self.input_RNN_times_train).mean()
        sigma_dt4t = np.log(self.input_RNN_times_train).std()

        mu_m = np.log(self.input_RNN_mags_train).mean()
        sigma_m = np.log(self.input_RNN_mags_train).std()
        
        mu_dt4r = np.log(self.input_MNN_times_train).mean()
        sigma_dt4r = np.log(self.input_MNN_times_train).std()        

        ## log-transformation and standardization

        dt4t_nmlz = layers.Lambda(lambda x: (K.log(x) - mu_dt4t) / sigma_dt4t )(dt4t)
        m4t_nmlz = layers.Lambda(lambda x: (K.log(x) - mu_m) / sigma_m )(m4t)
        
        dt4r_nmlz = layers.Lambda(lambda x: (K.log(x) - mu_dt4r) / sigma_dt4r )(dt4r)
        m4r_nmlz = layers.Lambda(lambda x: (K.log(x) - mu_m) / sigma_m )(m4r)
        
        ## temporal hidden layer ##
        
        hidden_time = layers.Dense(self.size_nn,activation='tanh',use_bias=False,kernel_initializer=abs_glorot_uniform,kernel_constraint=keras.constraints.NonNeg())(elapsed_time)

        ## the second and higher hidden layers
        for i in range(self.size_layer_chfn-1):
            hidden_time = layers.Dense(self.size_nn,activation='tanh',use_bias=False,kernel_initializer=abs_glorot_uniform,kernel_constraint=keras.constraints.NonNeg())(hidden_time) 
        
        ## temporal hidden layer ##

        ## spatial hidden layer ##
        
        hidden_space = layers.Dense(self.size_nn,activation='tanh',use_bias=False,kernel_initializer=abs_glorot_uniform,kernel_constraint=keras.constraints.NonNeg())(current_dist)

        ## the second and higher hidden layers
        for i in range(self.size_layer_chfn-1):
            hidden_space = layers.Dense(self.size_nn,activation='tanh',use_bias=False,kernel_initializer=abs_glorot_uniform,kernel_constraint=keras.constraints.NonNeg())(hidden_space) 

        ## spatial hidden layer ##

        ## spatial pdf calculation ##

        # hidden_total_space = layers.Multiply()([hidden_space, hidden_faults])
        
        cdf_r = layers.Dense(1, activation='tanh',use_bias=False,kernel_initializer=abs_glorot_uniform, kernel_constraint=keras.constraints.NonNeg() )(hidden_space)
        d_v_r = K.gradients(cdf_r,current_dist)[0]
        pdf_r = layers.Multiply()([d_v_r, 1.0 / (2 * 3.1415926 * (current_dist + 1e-10))])  

        ## spatial pdf calculation ##
        
        ## temporal modulation ##
        
        hi4t_nmlz = layers.Concatenate(axis=2)([dt4t_nmlz, m4t_nmlz])
        
        output_rnn_time = layers.LSTM(self.size_rnn, input_shape = (self.time_step - 1, 1), activation='tanh', stateful = stateful)(hi4t_nmlz)
        hidden_rnn_time = layers.Dense(self.size_nn, activation = "softplus")(output_rnn_time)

        hidden_total_time = layers.Multiply()([hidden_time, hidden_rnn_time])
        
        ## temporal modulation ##                


        ## spatial modulation ##

        if self.mod_type == 'U':

            hidden_nn_space_softmax = tf.ones_like(pdf_r, tf.float32)
            hidden_nn_space = tf.ones_like(pdf_r, tf.float32)
            
            pdf_r_weighted = layers.Lambda(lambda x: tf.reduce_mean(x, axis=1))(pdf_r)
            
        elif self.mod_type == 'T':
            
            hi4r_nmlz = dt4r_nmlz
    
            output_nn_space = layers.Dense(self.size_nn, activation = "tanh")(hi4r_nmlz)
            
            for i in range(self.size_layer_chfn-1):
                output_nn_space = layers.Dense(self.size_nn, activation = "tanh")(output_nn_space)
                
            # hidden_nn_space = layers.Dense(1, activation = "tanh")(output_nn_space)  
            hidden_nn_space = layers.Dense(1, activation = "softplus")(output_nn_space)  
            
            hidden_nn_space_softmax = layers.Lambda(lambda x: K.softmax(x, axis=1))(hidden_nn_space)
            
            pdf_r_softmax = layers.Multiply()([pdf_r, hidden_nn_space_softmax])
            
            pdf_r_weighted = layers.Lambda(lambda x: tf.reduce_sum(x, axis=1))(pdf_r_softmax)

        elif self.mod_type == 'M':
            
            hi4r_nmlz = m4r_nmlz
    
            output_nn_space = layers.Dense(self.size_nn, activation = "tanh")(hi4r_nmlz)
            
            for i in range(self.size_layer_chfn-1):
                output_nn_space = layers.Dense(self.size_nn, activation = "tanh")(output_nn_space)
                
            hidden_nn_space = layers.Dense(1, activation = "softplus")(output_nn_space)  
            
            hidden_nn_space_softmax = layers.Lambda(lambda x: K.softmax(x, axis=1))(hidden_nn_space)
            
            pdf_r_softmax = layers.Multiply()([pdf_r, hidden_nn_space_softmax])
            
            pdf_r_weighted = layers.Lambda(lambda x: tf.reduce_sum(x, axis=1))(pdf_r_softmax)
                    
        
        elif self.mod_type == 'J':
            
            output_nn_space_t = layers.Dense(self.size_nn, activation = "tanh")(dt4r_nmlz)
            for i in range(self.size_layer_chfn-1):
                output_nn_space_t = layers.Dense(self.size_nn, activation = "tanh")(output_nn_space_t)


            output_nn_space_m = layers.Dense(self.size_nn, activation = "tanh")(m4r_nmlz)
            for i in range(self.size_layer_chfn-1):
                output_nn_space_m = layers.Dense(self.size_nn, activation = "tanh")(output_nn_space_m)

        
            output_nn_space = layers.Add()([output_nn_space_t, output_nn_space_m])

            hidden_nn_space = layers.Dense(1, activation = "softplus")(output_nn_space)  
            
            hidden_nn_space_softmax = layers.Lambda(lambda x: K.softmax(x, axis=1))(hidden_nn_space)
            
            pdf_r_softmax = layers.Multiply()([pdf_r, hidden_nn_space_softmax])
            
            pdf_r_weighted = layers.Lambda(lambda x: tf.reduce_sum(x, axis=1))(pdf_r_softmax)
        
        ## spatial modulation ##

        Int_l = layers.Dense(1, activation='softplus', kernel_initializer=abs_glorot_uniform, kernel_constraint=keras.constraints.NonNeg() )(hidden_total_time) # cumulative hazard function, positive weights
        l = K.gradients(Int_l,elapsed_time)[0]  # hazard function
        
        self.model = Model(inputs=[elapsed_time, dt4t, m4t, current_dist, dt4r, m4r], outputs=[l, Int_l, pdf_r_weighted, pdf_r, cdf_r, hidden_nn_space_softmax, hidden_nn_space])

        epsilon = K.constant(1e-10, dtype='float32')  

        self.model.add_loss( -K.mean( ( K.log( epsilon + l ) - Int_l + K.log( pdf_r_weighted + epsilon ) ) ) )  # set loss function to be the negative log-likelihood function

        return self


    def compile(self,lr=0.01):
        
        optimizer = tf.compat.v1.train.AdamOptimizer(learning_rate=lr)
        self.model.compile(optimizer=optimizer)

        return self
    


    def save_weights(self,path):
        self.model.save_weights(path)
        return self


    def load_weights(self,path):
        tf.compat.v1.logging.set_verbosity(tf.compat.v1.logging.ERROR)
        self.model.load_weights(path)
        return self 


    def summary(self):
        return self.model.summary()


    def fit_eval(self, epochs=100, batch_size=256):
        
        es = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=10,restore_best_weights=True)

        history = self.model.fit([self.input_CHFN_train, self.input_RNN_times_train, self.input_RNN_mags_train, self.input_CDFN_train, self.input_MNN_times_train, self.input_MNN_mags_train],epochs=epochs,batch_size=batch_size,validation_data=([self.input_CHFN_val, self.input_RNN_times_val, self.input_RNN_mags_val, self.input_CDFN_val, self.input_MNN_times_val, self.input_MNN_mags_val], []),callbacks=[es],shuffle=True)

        return self
    
    
    def eval_train(self,batch_size=512):

        [self.lam_train, self.Int_lam_train, self.pdf_w_train, self.pdf_train, self.cdf_train, self.space_softmax_train, self.space_out_train] = self.model.predict([self.input_CHFN_train, self.input_RNN_times_train, self.input_RNN_mags_train, self.input_CDFN_train, self.input_MNN_times_train, self.input_MNN_mags_train],batch_size=batch_size)

        self.LL_t_train = np.log(self.lam_train.flatten()+1e-10) - self.Int_lam_train.flatten()
        self.LL_t_average_train = np.mean(self.LL_t_train)
        
        self.LL_s_train = np.log(self.pdf_w_train.flatten()+1e-10)
        self.LL_s_average_train = np.mean(self.LL_s_train)
        
        self.LL_ts_train = self.LL_t_train.flatten() + self.LL_s_train.flatten()
        self.LL_ts_average_train = np.mean(self.LL_ts_train)
        
        return self
        
    
    def eval_val(self,batch_size=512):

        [self.lam_val, self.Int_lam_val, self.pdf_w_val, self.pdf_val, self.cdf_val, self.space_softmax_val, self.space_out_val] = self.model.predict([self.input_CHFN_val, self.input_RNN_times_val, self.input_RNN_mags_val, self.input_CDFN_val, self.input_MNN_times_val, self.input_MNN_mags_val],batch_size=batch_size)

        self.LL_t_val = np.log(self.lam_val.flatten()+1e-10) - self.Int_lam_val.flatten()
        self.LL_t_average_val = np.mean(self.LL_t_val)
        
        self.LL_s_val = np.log(self.pdf_w_val.flatten()+1e-10)
        self.LL_s_average_val = np.mean(self.LL_s_val)
        
        self.LL_ts_val = self.LL_t_val.flatten() + self.LL_s_val.flatten()
        self.LL_ts_average_val = np.mean(self.LL_ts_val)
        
        return self
    
    def eval_test(self,batch_size=512):

        [self.lam_test, self.Int_lam_test, self.pdf_w_test, self.pdf_test, self.cdf_test, self.space_softmax_test, self.space_out_test] = self.model.predict([self.input_CHFN_test, self.input_RNN_times_test, self.input_RNN_mags_test, self.input_CDFN_test, self.input_MNN_times_test, self.input_MNN_mags_test],batch_size=batch_size)

        self.LL_t_test = np.log(self.lam_test.flatten()+1e-10) - self.Int_lam_test.flatten()
        self.LL_t_average_test = np.mean(self.LL_t_test)
        
        self.LL_s_test = np.log(self.pdf_w_test.flatten()+1e-10)
        self.LL_s_average_test = np.mean(self.LL_s_test)
        
        self.LL_ts_test = self.LL_t_test.flatten() + self.LL_s_test.flatten()
        self.LL_ts_average_test = np.mean(self.LL_ts_test)
        
        return self