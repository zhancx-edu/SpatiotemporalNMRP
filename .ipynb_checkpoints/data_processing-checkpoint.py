# data_processing.py

import numpy as np

def process_data(time_step, num_t, num_s, times, mags, locs_x, locs_y):
    """
    Prepares sequence data for the NPP model.
    """
    n = mags.shape[0]

    hist_t = np.array( [ times[i:i+time_step] for i in range(n-time_step) ]).reshape(n-time_step,time_step,1)
    hist_m = np.array( [ mags[i:i+time_step] for i in range(n-time_step)] ).reshape(n-time_step,time_step,1)
    hist_x = np.array( [ locs_x[i:i+time_step] for i in range(n-time_step) ]).reshape(n-time_step,time_step,1)
    hist_y = np.array( [ locs_y[i:i+time_step] for i in range(n-time_step) ]).reshape(n-time_step,time_step,1)   

    
    cur_t = times[-n+time_step:].reshape(n-time_step,1,1)    
    cur_x = locs_x[-n+time_step:].reshape(n-time_step,1,1) 
    cur_y = locs_y[-n+time_step:].reshape(n-time_step,1,1) 

    
    dis_xy = ((cur_x - hist_x) ** 2 + (cur_y - hist_y) ** 2) ** (0.5) 
    dis_ct = cur_t - hist_t
    dis_dt = np.diff(hist_t, axis = 1)
    
    elapsed_time = np.ediff1d(times[-n+time_step-1:]).reshape(n-time_step,1,1)

    return elapsed_time, dis_dt[:,-num_t:,:], hist_m[:,-num_t:,:], dis_xy[:,-num_s:,:], dis_ct[:,-num_s:,:], hist_m[:,-num_s:,:]