# train.py

# Code adapted from: 
# T. Omi, N. Ueda, and K. Aihara, 
# "Fully neural network based model for general temporal point processes", 
# Advances in Neural Information Processing Systems 32 (Neurips 2019), 2120 (2019).
# https://github.com/omitakahiro/NeuralNetworkPointProcess

# Samuel Stockman, Daniel J. Lawson, and Maximilian J. Werner.
# Forecasting the 2016–2017 Central Apennines earthquake sequence with a neural point process,
# Earth’s Future, 11(9): e2023EF003777, 2023.
# https://github.com/ss15859/Neural-Point-Process

# Datasets obtained from:
# Samuel Stockman, Daniel J. Lawson, and Maximilian J. Werner.
# Earthquakenpp: Benchmark datasets for earthquake forecasting with neural point processes,
# arXiv preprint arXiv:2410.08226, 2024.
# https://github.com/ss15859/EarthquakeNPP


import os
import sys
import numpy as np
import pandas as pd
import tensorflow as tf

# 从模型文件导入 NPP 类
from npp_model import NPP

# 设置环境变量
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'


def main():
    if len(sys.argv) < 3:
        print("Usage: python train.py [datasets_id] [input_type]")
        print("Example: python train.py SaltonSea T")
        sys.exit(1)
        
    datasets_id = sys.argv[1]
    input_type = sys.argv[2]
    
    print(f"Running experiment for dataset: {datasets_id}, type: {input_type}")

    if datasets_id == "SaltonSea":
        raw_catalog = pd.read_csv("./Datasets/QTM/SaltonSea_catalog.csv")
        auxiliary_start = pd.Timestamp('2008-01-01 00:00:00').timestamp() / 86400
        training_start = pd.Timestamp('2009-01-01 00:00:00').timestamp() / 86400
        validation_start = pd.Timestamp('2014-01-01 00:00:00').timestamp() / 86400
        testing_start = pd.Timestamp('2016-01-01 00:00:00').timestamp() / 86400
        testing_end = pd.Timestamp('2018-01-01 00:00:00').timestamp() / 86400
        cat_shape = np.load("./Datasets/QTM/SaltonSea_shape.npy")
        global_m0 = 1.0
        
        
    elif datasets_id == "SanJac":
        raw_catalog = pd.read_csv("./Datasets/QTM/SanJac_catalog.csv")
        auxiliary_start = pd.Timestamp('2008-01-01 00:00:00').timestamp() / 86400
        training_start = pd.Timestamp('2009-01-01 00:00:00').timestamp() / 86400
        validation_start = pd.Timestamp('2014-01-01 00:00:00').timestamp() / 86400
        testing_start = pd.Timestamp('2016-01-01 00:00:00').timestamp() / 86400
        testing_end = pd.Timestamp('2018-01-01 00:00:00').timestamp() / 86400
        cat_shape = np.load("./Datasets/QTM/SanJac_shape.npy")
        global_m0 = 1.0
        
    elif datasets_id == "WHITE":
        raw_catalog = pd.read_csv("./Datasets/WHITE/WHITE_catalog.csv")
        auxiliary_start = pd.Timestamp('2008-01-01 00:00:00').timestamp() / 86400
        training_start = pd.Timestamp('2009-01-01 00:00:00').timestamp() / 86400
        validation_start = pd.Timestamp('2014-01-01 00:00:00').timestamp() / 86400
        testing_start = pd.Timestamp('2017-01-01 00:00:00').timestamp() / 86400
        testing_end = pd.Timestamp('2021-01-01 00:00:00').timestamp() / 86400
        cat_shape = np.load("./Datasets/WHITE/WHITE_shape.npy")
        global_m0 = 0.6
    
    else:
        print(f"Error: Unknown dataset_id '{datasets_id}'")
        sys.exit(1)

    auxiliary_num = len(raw_catalog[(raw_catalog['time_days'] >= auxiliary_start) & (raw_catalog['time_days'] < training_start)])
    training_num = len(raw_catalog[(raw_catalog['time_days'] >= training_start) & (raw_catalog['time_days'] < validation_start)])
    validation_num = len(raw_catalog[(raw_catalog['time_days'] >= validation_start) & (raw_catalog['time_days'] < testing_start)])
    testing_num = len(raw_catalog[(raw_catalog['time_days'] >= testing_start) & (raw_catalog['time_days'] <= testing_end)])

    print(f"Dataset: {datasets_id}, Auxiliary N: {auxiliary_num}, Train N: {training_num}, Val N: {validation_num}, Test N: {testing_num}")

    num4s = auxiliary_num
    num4t = 50 - 1
    input_dim = max([num4t, num4s])

    data_t_train = raw_catalog['time_days'].values[auxiliary_num - input_dim: auxiliary_num + training_num]
    data_t_val = raw_catalog['time_days'].values[auxiliary_num  + training_num - input_dim: auxiliary_num + training_num + validation_num]
    data_t_test = raw_catalog['time_days'].values[auxiliary_num + training_num + validation_num - input_dim: auxiliary_num + training_num + validation_num + testing_num]

    data_m_train = raw_catalog['magnitude'].values[auxiliary_num - input_dim: auxiliary_num + training_num]
    data_m_val = raw_catalog['magnitude'].values[auxiliary_num  + training_num - input_dim: auxiliary_num + training_num + validation_num]
    data_m_test = raw_catalog['magnitude'].values[auxiliary_num + training_num + validation_num - input_dim: auxiliary_num + training_num + validation_num + testing_num]

    data_x_train = raw_catalog['x'].values[auxiliary_num - input_dim: auxiliary_num + training_num]
    data_x_val = raw_catalog['x'].values[auxiliary_num  + training_num - input_dim: auxiliary_num + training_num + validation_num]
    data_x_test = raw_catalog['x'].values[auxiliary_num + training_num + validation_num - input_dim: auxiliary_num + training_num + validation_num + testing_num]

    data_y_train = raw_catalog['y'].values[auxiliary_num - input_dim: auxiliary_num + training_num]
    data_y_val = raw_catalog['y'].values[auxiliary_num  + training_num - input_dim: auxiliary_num + training_num + validation_num]
    data_y_test = raw_catalog['y'].values[auxiliary_num + training_num + validation_num - input_dim: auxiliary_num + training_num + validation_num + testing_num]

    num_nn = 8
    num_layer = 5

    print("Initializing and training model...")
    npp = NPP(mod_type = input_type, time_step=input_dim, num4time = num4t, num4space = num4s, size_rnn=64, size_nn=num_nn, size_layer_chfn=num_layer)\
            .set_train_data(data_t_train, data_m_train, data_x_train, data_y_train)\
            .set_val_data(data_t_val, data_m_val, data_x_val, data_y_val)\
            .set_test_data(data_t_test, data_m_test, data_x_test, data_y_test)\
            .set_model(0)\
            .compile(lr=1e-3)\
            .fit_eval(epochs=1000,batch_size=256)\
            .eval_train()\
            .eval_val()\
            .eval_test()

    print("--- Test Results ---")
    print(f"LL_t_average_test: {npp.LL_t_average_test}")
    print(f"LL_s_average_test: {npp.LL_s_average_test}")
    print(f"LL_ts_average_test: {npp.LL_ts_average_test}")    

    log_filename = "ll_mnrp.log"
    with open(log_filename, "a") as log_file:
        log_file.write(f"{datasets_id}, {input_type}, {num4s}, {num_nn}, {num_layer}, {npp.LL_ts_average_train}, {npp.LL_t_average_train}, {npp.LL_s_average_train}, {npp.LL_ts_average_val}, {npp.LL_t_average_val}, {npp.LL_s_average_val}, {npp.LL_ts_average_test}, {npp.LL_t_average_test}, {npp.LL_s_average_test} \n")
    
    print(f"Results appended to {log_filename}")

if __name__ == "__main__":
    main()