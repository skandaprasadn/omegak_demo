# -*- coding: utf-8 -*-
"""
Created on Mon Mar 20 20:46:11 2021

@author: skand
"""
import numpy as np

class radar():
    def __init__(self):
        print("\nInitializing Radar...")
        # Radar Waveform Parameters
        self.radarparams = {
            'c' : 2.9979e8,
            'f0' : 77e9,        # Fc = 77 GHz for ADAS applications
            'alpha' : 60e12,    # Chirp rate
            'PRI' : 93.2e-6,    # PRI
            'Fsamp' : 18.75e6,  #Sampling Frequency
            'Nsamp' : 1024
            }
        self.radarparams['chirp_bw'] = self.radarparams['alpha']*self.radarparams['Nsamp']/self.radarparams['Fsamp']
        # Radar Sensing Parameters for Synthetic Aperture
        self.rdr_sensing_params = {
            'syn_aper_center' : 0,
            'syn_aper_len' : 10,
            'radar_vel' : 10
            }
        # Reference vectors to store frequency, time, and other coordinate-axes
        self.ref_vecs = {
            }
        # Dict to store received echoes and processing data arrays
        self.data = {
            }



    # Generate slow time sample positions   
    def gen_slow_time_pos(self):
        # Generate slow-time sample positions 
        syn_aper_center = self.rdr_sensing_params['syn_aper_center']           # Starting slow-time position 
        syn_aper_len = self.rdr_sensing_params['syn_aper_len']                 # Synthetic Aperture Length
        radar_vel = self.rdr_sensing_params['radar_vel']                       # Radar platform linear velocity

        # Generate slow-time sensor positions along the azimuth axis
        # There is no slow-time sample time consideration - assuming a stop-and-hop approximation
        # However, it should be possible to compensate for platform motion within a PRI if need be
        u = np.arange(syn_aper_center - syn_aper_len/2, syn_aper_center + syn_aper_len/2, self.radarparams['PRI']*radar_vel)
        self.ref_vecs['slow_time_pos'] = u


        
    # Generate Fast time timestamps
    def gen_timestamps(self, max_delay):
        # Receive Processor holds number of samples based on estimated max. 
        # delay for chosen max. range and swath size
        timevals = np.arange(0, max_delay, 1/self.radarparams['Fsamp'])
        # timevals = np.linspace(0, self.radarparams['Nsamp']/self.radarparams['Fsamp'], self.radarparams['Nsamp'])
        
        self.ref_vecs['timestamps'] = timevals
        return timevals



    # Generate the datacube of appropriate size to store received echoes            
    def init_data_array(self):
        # Initialize a data array to store the receive echoes
        echocube = np.zeros((len(self.ref_vecs['slow_time_pos']), len(self.ref_vecs['timestamps']))) + 1j*np.zeros((len(self.ref_vecs['slow_time_pos']), len(self.ref_vecs['timestamps'])))
        echocube = echocube.astype('complex64')
        self.data['echoes'] = echocube



    # Generate echo from single scatterer for a single radar position
    def gen_single_echo(self, rdr_x, rdr_y, obj_x, obj_y, obj_refl):
        f0 = self.radarparams['f0']
        alpha = self.radarparams['alpha']
        t = self.ref_vecs['timestamps']
        Ns = self.radarparams['Nsamp']
        Fs = self.radarparams['Fsamp']
        
        # Generate 2-D range delays for a given object in scene to radar aperture array
        range_dly = 2*np.sqrt((rdr_x - obj_x)**2 + (rdr_y - obj_y)**2)/self.radarparams['c']
        
        # Generate the LFM echo signals and store as 64-bit complex datatype
        echo_wave = obj_refl*np.multiply(np.exp(1j*2*np.pi*range_dly*(f0 + alpha*t)),\
                                         np.where(np.multiply(t >= range_dly, t <= (range_dly + Ns/Fs)),1,0))
        echo_wave = echo_wave.astype('complex64')
        return echo_wave
