//
//  Material.h
//  Raytracer
//
//  Created by Piotr Didyk on 14.07.21.
//

#ifndef Material_h
#define Material_h

#include "glm/glm.hpp"
#include "ImageReader.h"

/**
 Structure describing a material of an object
 */
struct Material
{
    glm::vec3 ambient = glm::vec3(0.0);
    glm::vec3 diffuse = glm::vec3(1.0);
    glm::vec3 specular = glm::vec3(0.0);
    float shininess = 0.0f;
    float reflection = 0.0f; /*1.0 means it reflects all, 0.0 means it reflects 0% */
    bool refracts = false;
    float refractiveIndex = 1.0f;
    glm::vec3 absorption = glm::vec3(0.0f); /* Per-channel absorption coefficient (Beer-Lambert). The bigger, the more of that channel is absorbed per unit distance */

    ImageReader *texture = nullptr;
    ImageReader *normalMap = nullptr; 
    ImageReader *ambientOcclusionMap = nullptr;
    ImageReader *roughnessMap = nullptr;
    glm::vec2 textureScaling = glm::vec2(1.0);

    /* Procedural textures based on Perlin noise. They are computed from the 3D position of the
       shaded point, so they need no texture coordinates and work on any object, meshes included. */
    bool noiseMarble = false;                  /* Marble pattern: `diffuse` is the stone, `noiseColor` the veins */
    glm::vec3 noiseColor = glm::vec3(0.0f);    /* Second colour of the pattern */
    float noiseScale = 1.0f;                   /* Frequency of the noise: bigger gives smaller features */
    float noiseBump = 0.0f;                    /* Strength of the bumps that the noise adds to the normal, 0 = none */
};

#endif /* Material_h */
