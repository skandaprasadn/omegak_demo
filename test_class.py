# -*- coding: utf-8 -*-
"""
Created on Mon Mar 18 00:46:19 2021

@author: skand
"""

import sys
sys.path.append(".")
import gc

import numpy as np
from matplotlib import pyplot as plt

from scene_class import scene as scene
from radar_class import radar
from rx_chirp_processing_class import chirp_processing
from omega_k import omegak_processing
from omegak_plots import plot_all   

#class __call__():
def main():
    # Setup detailed print statements & plot (Y/N)
    DEBUG = 'N'
    
    
    #########       Initialize Parameters     #########
    gnd_scene = scene()             # Instantiate scene class & Initialize Scene Parameters 
    rdr = radar()                   # Instantiate radar class & Initialize Radar Parameters
    chirp = chirp_processing()      # Generate chirps
    omegak = omegak_processing()    # Instantiate omega_k processing class
    # wkplots = omegak_plots()        # Instantiate plotting class


    
    ################       SETUP SCENE & REMOTE SENSING        ################

    # Update scene parameters - Edit these values to configure the scene
    MaxRange = 30
    SwathSize = 6
    SwathCenter = 0
    NumObj = 50
    
    gnd_scene.params.update(MaxRange = 30, SwathSize = 6, SwathCenter = 0, NumObj = 50)
        # gnd_scene.params.update(MaxRange, SwathSize, SwathCenter, NumObj)
    print("\nGenerating Scene ...")
    print(f"\n Number of scatterers = {NumObj}\n")
    gnd_scene.gen_scene()                            # Generate scene
    
    # Update sensing aperture parameters
    print("\nUpdating Remote Sensing Parameters ...")
    rdr.rdr_sensing_params.update(syn_aper_center = 0, syn_aper_len = 2, radar_vel = 10)
    
    rdr.rdr_sensing_params['azimuth_oversample'] = np.maximum(int(np.ceil(gnd_scene.params['SwathSize']/rdr.rdr_sensing_params['syn_aper_len'])),1)


    #############       SETUP SENSING PATH AND PARAMETERS         #############    

    rdr.gen_slow_time_pos()                    # Generate slow-time radar positions
    
    # Create fast-time timestamps to create array for receive echoes
    # max_delay = rdr.radarparams['PRI'] + (2*np.sqrt((gnd_scene.params['MaxRange']**2 + (gnd_scene.params['SwathSize'] + gnd_scene.params['SwathCenter'])**2)))/(rdr.radarparams['c'])
    max_delay = rdr.radarparams['Nsamp']/rdr.radarparams['Fsamp'] + (2*np.sqrt((gnd_scene.params['MaxRange']**2 + (gnd_scene.params['SwathSize'] + gnd_scene.params['SwathCenter'])**2)))/(rdr.radarparams['c'])

    # Generate data-array
    time_stamps = rdr.gen_timestamps(max_delay)          # Generate fast-time stamps
    rdr.init_data_array()                                # Generate echo data array
    


    ########    GENERATE RECEIVE ECHOES & PERFORM DE-RAMP PROCESSING    #######
    
    print("\nGenerating return echoes ...")
    chirp.gen_echoes(rdr.data['echoes'], rdr, gnd_scene)
    # chirp_processing.gen_echoes(rdr.data['echoes'], rdr, gnd_scene)               # Generate radar echoes
    print("\nPerforming dechirp Processing...")
    chirp.deramp_processing(rdr.data['echoes'], rdr)    # deramp processing 
    
    # Memory management
    gc.collect()
    
    
    
    ##########    PERFORM OMEGA-K PROCESSING OF DECHIRPED ECHOES      #########
    print("\nPerforming Omega-k Processing...")
    omegak.process(gnd_scene, rdr, DEBUG)
    gc.collect()



                
    #############    2D FOURIER INVERSION TO GET FINAL IMAGE      ############
    print('\nPerforming FFT inversion to recover image...')

    
    img_out = np.fft.ifft2(rdr.data['stolt_out'])
    
    img_out = img_out.astype('complex64')
    
    
    # del rdr.data['stolt_out']
    
    # Increasing negative range frequencies translates to increasing range, thus
    # need to flip the output image
    img_out = np.fliplr(img_out)
    gc.collect()
    print('... Image Inversion Complete.\n')
    
    



    ########################          PLOTS           #########################
    print('Generating Images....\n')
    
    # from wkplots import (
    # plot_scene,
    # plot_raw_echoes,
    # plot_slow_time_fft,
    # plot_stolt_output,
    # plot_final_image,
    # )
 
    
    plot_all(gnd_scene, rdr, img_out)
    
    # Define Supported Scene extents
    cr_max = rdr.rdr_sensing_params['cr_max']
    cr_min = rdr.rdr_sensing_params['cr_min']
    rng_min = rdr.rdr_sensing_params['rng_min']
    rng_max = gnd_scene.params['MaxRange']
    rng_max = rdr.rdr_sensing_params['rng_max']
    # c*Fs/2 * NSamp/Fsamp / 2*alpha*Nsamp/Fsamp
    # rng_max = 3e8*rdr.radarparams['Fsamp']*0.5*rdr.radarparams['PRI']/(2*rdr.radarparams['chirp_bw'])
    idx_max = int(np.ceil(img_out.shape[1]*(gnd_scene.params['MaxRange']/rng_max)))
    min_swath_view = np.minimum(gnd_scene.params['SwathCenter'] - gnd_scene.params['SwathSize']/2, rdr.rdr_sensing_params['syn_aper_center'] - rdr.rdr_sensing_params['syn_aper_len']/2)
    max_swath_view = np.maximum(gnd_scene.params['SwathCenter'] + gnd_scene.params['SwathSize']/2, rdr.rdr_sensing_params['syn_aper_center'] + rdr.rdr_sensing_params['syn_aper_len']/2)

    
    # Plot the Scene
   # wkplots.plot_scene(gnd_scene, rdr)
    
    # plt.figure()
    # plt.xlabel('Slant range (m)')
    # plt.ylabel('Azimuthal/Cross-Range (m)')
    # plt.title('Simulated Scene and Radar Sample locations')
    # plt.scatter(gnd_scene.scene['XScat'],gnd_scene.scene['YScat'],s=gnd_scene.scene['ReflStrengths'], c='#000000') #, \
    #             # c=gnd_scene.scene['ReflStrengths'],cmap='jet')
    # plt.scatter(np.zeros(len(rdr.ref_vecs['slow_time_pos'])),rdr.ref_vecs['slow_time_pos'])
    # plt.grid()

    # plt.xlim(0,gnd_scene.params['MaxRange'])
    # plt.ylim(min_swath_view, max_swath_view)
    # plt.legend(('Objects', 'Radar'))

    # Plot the recovered image
    
    plt.figure()
    plt.xlabel('Slant range (m)')
    plt.ylabel('Azimuthal/Cross-Range (m)')
    plt.title('Recovered Image (log magnitude)')
    plt.imshow(20*np.log(1+np.abs(img_out[:,0:idx_max])), cmap='jet', aspect='auto', origin='lower', extent=[rng_min, 2*rng_max, cr_min, cr_max])

    # UPD
    plt.xlim(0,gnd_scene.params['MaxRange'])
    plt.ylim(min_swath_view, max_swath_view)
    
    plt.show()


    # UPDATE: Superimposed Recovered Image over original scene scattermap
    plt.figure()
    plt.xlabel('Slant range (m)')
    plt.ylabel('Azimuthal/Cross-Range (m)')
 #   plt.title('Simulated Scene and Radar Sample locations')

#    plt.xlabel('Slant range (m)')
 #   plt.ylabel('Azimuthal/Cross-Range (m)')
    plt.title('Recovered Image (log magnitude)')
    plt.imshow(20*np.log(1+np.abs(img_out[:,0:idx_max])), cmap='jet', aspect='auto', origin='lower', extent=[rng_min, 2*rng_max, cr_min, cr_max])

    plt.scatter(gnd_scene.scene['XScat'],gnd_scene.scene['YScat'],s=0.07*gnd_scene.scene['ReflStrengths'], c='#FF0000', marker='+', alpha=0.7) #, \
                # c=gnd_scene.scene['ReflStrengths'],cmap='jet')
    plt.scatter(np.zeros(len(rdr.ref_vecs['slow_time_pos'])),rdr.ref_vecs['slow_time_pos'])
    plt.legend(('Objects', 'Radar'))
    plt.grid()

    plt.xlim(0,gnd_scene.params['MaxRange'])
    plt.ylim(min_swath_view, max_swath_view)


    # UPD
    plt.xlim(0,gnd_scene.params['MaxRange'])
    plt.ylim(min_swath_view, max_swath_view)
    
    plt.show()



    # DEBUG PLOTS
    if DEBUG == 'Y':
        # Plot the received slow and fast time echoes & Deramped output
        plt.figure()
        plt.title('Raw echoes')
        plt.xlabel('Range (m) - mapped from signal delay to range')
        plt.ylabel('Slow-time chirp number')
        plt.imshow(np.real(rdr.data['echoes']),cmap='seismic', aspect='auto', extent=[0,gnd_scene.params['MaxRange'],0, len(rdr.ref_vecs['slow_time_pos'])-1], origin='lower')
        plt.show()
            
        plt.figure()
        plt.title('2D FFT')
        plt.xlabel('frequency (Hz)')
        plt.ylabel('k_x')
        plt.imshow(np.abs(rdr.data['fft2d_out']), cmap='seismic', aspect='auto', extent=[-rdr.radarparams['Fsamp']/2, rdr.radarparams['Fsamp']/2, 0, len(rdr.ref_vecs['slow_time_pos'])-1])
        plt.show()
    
        plt.figure()
        plt.title('Recovered Image (linear scale)')
        plt.imshow(np.abs(np.fft.ifftshift(img_out)), cmap='seismic', aspect='auto')
        plt.show()
    
    print("Processing Complete.")



if __name__ == "__main__":
    main()