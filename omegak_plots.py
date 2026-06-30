# -*- coding: utf-8 -*-
"""
Created on Tue Mar 18 21:31:59 2021

@author: skand

Defines methods called for plotting scene, spectra, and recovered SAR images
"""

import matplotlib.pyplot as plt
import numpy as np


# PLOT Simulated Scene as scatter plot with Radar sensing bounds
def plot_scene(gnd_scene, rdr):

    max_range = gnd_scene.params['MaxRange']
    swath_center = gnd_scene.params['SwathCenter']
    swath_size = gnd_scene.params['SwathSize']
    aper_center = rdr.rdr_sensing_params['syn_aper_center']
    aper_len = rdr.rdr_sensing_params['syn_aper_len']

                             
    # Define max and min cross-range bounds for plot
    min_swath_view = np.minimum(swath_center - swath_size/2, aper_center - aper_len/2)
    max_swath_view = np.maximum(swath_center + swath_size/2, aper_center + aper_len/2)

    plt.figure()
    plt.title('Simulated Scene and Radar Sample locations')
    plt.xlabel('Slant range (m)')
    plt.ylabel('Azimuthal/Cross-Range (m)')

    # Scatterer Positions
    plt.scatter(gnd_scene.scene['XScat'],gnd_scene.scene['YScat'],s=gnd_scene.scene['ReflStrengths'], c='#000000') #, \
                # c=gnd_scene.scene['ReflStrengths'],cmap='jet')
    # Radar aperture sensor positions
    plt.scatter(np.zeros(len(rdr.ref_vecs['slow_time_pos'])),rdr.ref_vecs['slow_time_pos'])
    plt.grid(True)

    plt.xlim(0,max_range)
    plt.ylim(min_swath_view, max_swath_view)
    plt.legend(('Objects', 'Radar Aperture'))



# PLOT Raw echoes
def plot_raw_echoes(rdr):
    plt.figure()
    plt.title("Rx Raw Range-Frequency Echoes")
    plt.imshow(np.abs(rdr.data["echoes"]), cmap="seismic", aspect="auto")
    # plt.imshow(np.real(rdr.data['echoes']),cmap='seismic', aspect='auto', extent=[0,gnd_scene.params['MaxRange'],0, len(rdr.ref_vecs['slow_time_pos'])-1], origin='lower')

    plt.xlabel("Fast-time / Range-frequency sample")
    plt.ylabel("Slow-time / Aperture sample")
    plt.colorbar(label="Magnitude")
    plt.show()


# PLOT magnitudes of the slow-time FFT output
def plot_slow_time_fft(rdr):
    plt.figure()
    plt.title("Slow-Time FFT Output")
    plt.imshow(np.abs(rdr.data["fft2d_out"]), cmap="seismic", aspect="auto")
    plt.xlabel("Range-frequency sample")
    plt.ylabel("Azimuth wavenumber sample")
    plt.show()



# PLOT the Stolt map samples in wavenumber domain 
def plot_stolt_output(rdr):
    plt.figure()
    plt.title("Stolt Interpolated 2D Transform")
    plt.imshow(np.abs(rdr.data["stolt_out"]), cmap="gray", aspect="auto")
    plt.xlabel("Range wavenumber sample")
    plt.ylabel("Azimuth wavenumber sample")
    plt.show()


# PLOT final recovered image, with overlay of original scene if provided as additional input
def plot_final_image(rdr, img_out, gnd_scene=None):
    plt.figure()
    plt.title("Omega-K Reconstructed Image (log magnitude)")
    # plt.imshow(
    #     np.abs(rdr.data["image"]),
    #     cmap="gray",
    #     aspect="auto",
    #     extent=[
    #         rdr.rdr_sensing_params.get("rng_min", 0),
    #         rdr.rdr_sensing_params.get("rng_max", rdr.data["image"].shape[1]),
    #         rdr.rdr_sensing_params.get("cr_min", 0),
    #         rdr.rdr_sensing_params.get("cr_max", rdr.data["image"].shape[0]),
    #     ],
    # )
    plt.imshow(20*np.log(1+np.abs(img_out[:,0:int(np.ceil(img_out.shape[1]*(gnd_scene.params['MaxRange']/gnd_scene.params['MaxRange'])))])), cmap='jet', aspect='auto', origin='lower', extent=[rdr.rdr_sensing_params['rng_min'], 2*gnd_scene.params['MaxRange'], rdr.rdr_sensing_params['cr_min'], rdr.rdr_sensing_params['cr_max']])
    plt.xlabel("Slant Range (m)")
    plt.ylabel("Cross-range (m)")
    plt.colorbar(label="Magnitude")
    plt.show()


    
    # plt.title('Recovered Image (log magnitude)')

    # # UPD
    # plt.xlim(0,gnd_scene.params['MaxRange'])
    # plt.ylim(min_swath_view, max_swath_view)
    

    
    
# ALL PLOTS
def plot_all(scene, rdr, rec_image):
    """
    Plot all available debug figures.
    """

    plot_scene(scene, rdr)
    # plot_radar_positions(rdr)
    plot_raw_echoes(rdr)

    if "fft2d_out" in rdr.data:
        plot_slow_time_fft(rdr)

    if "stolt_out" in rdr.data:
        plot_stolt_output(rdr)

    # if "image" in rdr.data:
    plot_final_image(rdr, rec_image, scene)