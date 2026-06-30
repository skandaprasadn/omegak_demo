# -*- coding: utf-8 -*-
"""
Created on Mon Mar 20 18:12:35 2021

@author: skand
"""
import gc
import numpy as np
from matplotlib import pyplot as plt
from scipy.interpolate import CubicSpline

class omegak_processing():

    #UPDATE : Not used currently (Rx chirp processing automatically generates fast-time spectrum)
    def range_fft(self, rx_data_arr):
        return np.fft.fft(rx_data_arr, axis=1).astype(np.complex64)
    
    def slow_time_fft(self, scene, rdr, array_in):
        # Need to pad the azimuth samples in case the scene is larger than synthetic aperture
        pad_factor = int((rdr.rdr_sensing_params['azimuth_oversample'] - 1)*array_in.shape[0])
        array_in = np.pad(array_in, ((int(np.floor(pad_factor)), int(np.floor(pad_factor))), (0, 0)))

        # Perform Azimuth FFT
        f_k = np.fft.fft(array_in, axis=0)
        f_k = f_k.astype('complex64')
        f_k_fftshift = np.fft.fftshift(f_k, axes=0)
        return f_k_fftshift


    
    def interpolate_vals(self, rdr, scene):
        
        # Generate full size grid from -kw_max to +kw_max in both directions
        kw = rdr.ref_vecs['range_k']

        delta_uy = rdr.rdr_sensing_params['radar_vel']*rdr.radarparams['PRI']
        delta_kw = kw[1] - kw[0]

        kw_max = np.amax(kw)
        delta_ku = 2*np.pi/(delta_uy*rdr.data['fft2d_out'].shape[0])

        ku = np.linspace(-np.pi/delta_uy, np.pi/delta_uy, rdr.data['fft2d_out'].shape[0])
        rdr.ref_vecs['ku_array'] = ku
        
        if(np.abs(kw[0]) <= np.abs(ku[0])):
            kx_min = 0
        else:
            kx_min = np.sqrt(kw[0]**2 - ku[0]**2)          # Min value of kw and max value of ku

        kx_recon_grid_vals = np.arange(kx_min, kw_max, delta_kw)
        
        # Reconstructed image extents
        rdr.rdr_sensing_params['cr_min'] = -np.pi/delta_ku
        rdr.rdr_sensing_params['cr_max'] = np.pi/delta_ku
        rdr.rdr_sensing_params['rng_min'] = 0
        rdr.rdr_sensing_params['rng_max'] = np.pi/delta_kw

        stolt_interp_out = np.zeros((len(rdr.ref_vecs['ku_array']), len(kx_recon_grid_vals)), dtype='complex64')

        data_arr = rdr.data['fft2d_out']
        # data_arr = np.flip(rdr.data['fft2d_out'], axis=0)
        # data_arr = np.fft.fftshift(np.flip(rdr.data['fft2d_out'], axis=None), axes=0)
        
        for ku_idx in range(len(ku)):
            
            #UPDATE: Fix NaN issues in earlier check for negative square root
            
            # Stolt Mapping
            kx_vals_sq = (np.square(kw) - np.square(ku[ku_idx]))

            # Only pick the valid data points. Stolt mapping sometimes causes 
            # sqrt of negative number, especially if slow-time sampling density
            # is better than lambda/2
            kx_vals_valid = kx_vals_sq >= 0

            kx_vals = np.sqrt(kx_vals_sq[kx_vals_valid])
            data_vals = data_arr[ku_idx, kx_vals_valid]

                        
            # Interpolate the Spectrum onto a uniform grid
            if len(kx_vals) != 0 :
                # cs = CubicSpline(kx_vals, data_vals)
                # stolt_interp_out[ku_idx, :] = cs(kx_recon_grid_vals)
                # stolt_interp_out[ku_idx, :] = np.interp(kx_recon_grid_vals, kx_vals, data_vals)
                stolt_interp_out[ku_idx, :] = np.interp(kx_recon_grid_vals, kx_vals, data_vals, left=0, right=0)
            
        # stolt_interp_out = np.pad(np.nan_to_num(stolt_interp_out), ((stolt_interp_out.shape[0],stolt_interp_out.shape[0]), (stolt_interp_out.shape[1],0)))
        stolt_interp_out = stolt_interp_out.astype('complex64')

        return stolt_interp_out

        
        
    def process(self, scene, rdr, DEBUG):
        mf_array = rdr.data['echoes']

        # Perform slow-time FFT after previous fast-time FFT which is automatically done in deramp processing
        print('\nPerforming Azimuthal FFT on Residual phase-corrected echoes...')
        rdr.data['fft2d_out'] = self.slow_time_fft(scene, rdr, mf_array)
        gc.collect()
        
        
        # Perform Stolt Mapping & Interpolation of wavenumber variables
        print('\nPerforming Stolt Mapping and Interpolation')
        rdr.data['stolt_out'] = self.interpolate_vals(rdr, scene)
        print('... Stolt Mapping & Interpolation Complete.\n')
        
        if DEBUG != 'Y':
            print('Deleting large arrays for memory optimization.')
            # del rdr.data['fft2d_out'], rdr.data['echoes'], mf_array
            del rdr.data['fft2d_out'], mf_array
        # DEBUG PLOTS
        # if DEBUG == 'Y':
        # plt.figure()
        # plt.title('Stolt Interpolated 2D Transform')
        # plt.imshow(np.abs(rdr.data['stolt_out']), cmap='gray', aspect='auto')
        # plt.show()
    
        return
            

