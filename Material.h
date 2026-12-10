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
    float noiseVeins = 0.35f;                  /* Width of the veins of the marble, 0..1: smaller gives thinner veins */
    float noiseBump = 0.0f;                    /* Strength of the bumps that the noise adds to the normal, 0 = none */

    /* Colour that mirror reflections are multiplied with: white for polished stone or glass coatings,
       the colour of the metal for metals (gold reflects a golden image of its surroundings) */
    glm::vec3 reflectionTint = glm::vec3(1.0f);

    /* Light that the surface gives off by itself (a star, glowing gas). It is added to the shading
       and does not depend on the lights or on shadows */
    glm::vec3 emission = glm::vec3(0.0f);

    ImageReader *opacityMap = nullptr;         /* How solid the surface is at each point, 0 = fully transparent. Used by rings */
    bool noiseDisc = false;                    /* Disc of glowing gas: opacity and emission come from Perlin noise */
    bool castsShadow = true;                   /* False for objects that must not block light, such as the glowing sphere drawn around a light */
};

#endif /* Material_h */
