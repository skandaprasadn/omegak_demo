# -*- coding: utf-8 -*-
"""
Created on Mon Mar 20 14:08:04 2021

@author: skand
"""
import numpy as np
from radar_class import radar

class chirp_processing():
    
    # Generate Echoes from Scene 
    # NOTE: Currently slow nested for-loops. Look to Vectorize.

    def gen_echoes(self, rx_data_arr, rdr, SceneObj):
        # obj_idx = 0
        for pri_idx in range(len(rdr.ref_vecs['slow_time_pos'])):
            for obj_idx in range(SceneObj.params['NumObj']):
                rx_data_arr[pri_idx, :] = rx_data_arr[pri_idx, :] + \
                    rdr.gen_single_echo(0, rdr.ref_vecs['slow_time_pos'][pri_idx], \
                                          SceneObj.scene['XScat'][0][obj_idx], \
                                              SceneObj.scene['YScat'][0][obj_idx],\
                                                  SceneObj.scene['ReflStrengths'][0][obj_idx])

    
    # Define Range Wavenumbers based on chirp frequencies

    def define_range_wavenumbers(self, rdr):
        c = rdr.radarparams['c']
        # alpha = rdr.radarparams['alpha']
        # bw = rdr.radarparams['PRI']*rdr.radarparams['alpha']
        bw = rdr.radarparams['Nsamp']*rdr.radarparams['alpha']/rdr.radarparams['Fsamp']
        k_range = (4*np.pi*rdr.radarparams['f0']/c) + np.linspace(0, 4*np.pi*(bw)/c, len(rdr.ref_vecs['timestamps']))
        # k_range = (4*np.pi*rdr.radarparams['f0']/c) + np.linspace(0, 4*np.pi*(bw)/c, rdr.radarparams['Nsamp'])
        rdr.ref_vecs['range_k'] = k_range


    # Deramp processing of echoes
    
    def deramp_processing(self, rx_data_arr, rdr):
        self.define_range_wavenumbers(rdr)      # Define down-range wavenumbers based on dechirp reference
    
    
