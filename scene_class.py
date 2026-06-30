# -*- coding: utf-8 -*-
"""
Created on Mon Mar 19 04:36:46 2021

@author: skand
"""

import numpy as np
from numpy import random, meshgrid


class scene():
    def __init__(self):
        print("\nInitializing Scene with default values...")
        self.params = {
            'MaxRange' : 100,
            'SwathSize' : 200,
            'SwathCenter' : 0,
            'MaxReflStrength' : 20,
            'NumObj' : 1
            }
        
    # Generate a random scene based on given number of objects, maximum range,
    # swath size and swath center.
    def gen_scene(self):
        NumObj = self.params['NumObj']
        MaxRange = self.params['MaxRange']
        SwathSize = self.params['SwathSize']
        XScat = MaxRange*random.rand(1,NumObj)
        YScat = SwathSize*random.rand(1,NumObj) - SwathSize/2 + self.params['SwathCenter']
        ReflStrengths = self.params['MaxReflStrength']*random.rand(1,NumObj)
        self.scene = {}
        self.scene['XScat'] = XScat
        self.scene['YScat'] = YScat
        self.scene['ReflStrengths'] = ReflStrengths
        
        print("X = ", np.around(self.scene['XScat'],2))
        print("Y = ", np.around(self.scene['YScat'],2))
        print("Reflective Strength = ", np.around(self.scene['ReflStrengths'], 2))
        
        return self

