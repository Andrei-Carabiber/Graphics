/**
@file main.cpp
*/

// Compiled without optimisation (plain "g++ main.cpp") the render takes 13 times longer: 23 minutes
// instead of under 2. This switches the optimisation on for GCC even when -O2 is not on the command
// line; "inline" is needed too, because without -O2 the compiler does not inline the small glm functions.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("O2,inline")
#endif

#define _USE_MATH_DEFINES
#include <cmath>

#include <iostream>
#include <fstream>
#include <ctime>
#include <vector>
#include "glm/glm.hpp"
#include "glm/gtx/transform.hpp"
#include "glm/gtc/epsilon.hpp"
#include "Image.h"
#include "ImageReader.h"
#include "Material.h"
#include <string>
#include <sstream>
#include <thread>
#include <atomic>
#include <chrono>
#include <random>
#include <algorithm>
#include <numeric>

using namespace std;
using glm::mat4;
using glm::vec3;
using glm::vec4;

#define M_TWO_PI 6.28318530717958647693	   // 2*pi
#define M_1_TWO_PI 0.159154943091895335769 // 1/2pi

Material air = []
{
	Material m;
	m.refracts = true;
	m.refractiveIndex = 1.0f;
	return m;
}();

class Object;

/**
 Class representing a single ray.
 */
class Ray
{
public:
	glm::vec3 origin;	 ///< Origin of the ray
	glm::vec3 direction; ///< Direction of the ray
	int recursionDepth;
	Material *comingFromMaterial = &air; // If there is from water to glass then this would be water. If it's air then it's empty
	Object *ignoredObject = nullptr;	 ///< Object that this ray passes through without seeing it (the black hole that has just bent it)
	/**
	 Contructor of the ray
	 @param origin Origin of the ray
	 @param direction Direction of the ray
	 */

	Ray(glm::vec3 origin, glm::vec3 direction) : origin(origin), direction(direction)
	{
		recursionDepth = 4;
	}
	Ray(glm::vec3 origin, glm::vec3 direction, int recursionDepth) : origin(origin), direction(direction), recursionDepth(recursionDepth)
	{
	}
};

/**
 Structure representing the even of hitting an object
 */
struct Hit
{
	bool hit;				///< Boolean indicating whether there was or there was no intersection with an object
	glm::vec3 normal;		///< Normal vector of the intersected object at the intersection point
	glm::vec3 intersection; ///< Point of Intersection
	float distance;			///< Distance from the origin of the ray to the intersection point
	Object *object;			///< A pointer to the intersected object
	glm::vec2 uv = glm::vec2(0.0f); ///< Texture coordinates at the intersection point, filled in by meshes
	int face = -1;					///< Index of the triangle that was hit, filled in by meshes
};

glm::vec3 sampleTexture(ImageReader *texture, glm::vec2 uv)
{
	int W = texture->width();
	int H = texture->height();

	int i = glm::clamp(int(uv.x * W), 0, W - 1);
	int j = glm::clamp(int(uv.y * H), 0, H - 1);

	return texture->getPixel(i, j);
}

/**
 Normal mapping for surfaces that know in which directions their texture coordinates grow (meshes, boxes, boards)
 @param normal Normal of the surface at the point
 @param tangent Direction along the surface in which u grows (does not have to be normalized or exactly perpendicular to the normal)
 @param bitangent Direction along the surface in which v grows
 @return The normal read from the map, in the space of the scene
 */
glm::vec3 applyNormalMap(ImageReader *normalMap, glm::vec2 uv, glm::vec3 normal, glm::vec3 tangent, glm::vec3 bitangent)
{
	// Make the tangent perpendicular to the normal and rebuild the bitangent from the two,
	// on the same side as the given one
	glm::vec3 T = tangent - glm::dot(tangent, normal) * normal;
	if (glm::dot(T, T) < 1e-20f)
		return normal;
	T = glm::normalize(T);
	glm::vec3 B = glm::cross(normal, T);
	if (glm::dot(B, bitangent) < 0.0f)
		B = -B;

	glm::vec3 n = 2.0f * sampleTexture(normalMap, uv) - 1.0f;
	return glm::normalize(n.x * T + n.y * B + n.z * normal);
}

/**
 General class for the object
 */
class Object
{

public:
	glm::vec3 color;   ///< Color of the object
	Material material; ///< Structure describing the material of the object
					   /** A function computing an intersection, which returns the structure Hit */

	glm::mat4 transformationMatrix{1.0f};
	glm::mat4 inverseTransformationMatrix{1.0f};
	glm::mat4 normalMatrix{1.0f};
	virtual Hit intersect(Ray ray) = 0;

	// Return (u, v) coordinates of texture
	virtual glm::vec2 getUVCoordinates(Hit hit) = 0;

	virtual glm::vec3 getMappedNormal(Hit hit, glm::vec2 uv)
	{
		return hit.normal;
	}

	/**
	 Objects that bend light instead of having a surface (the black hole) return true here
	 and give the colour that is seen along the ray after bending it
	 */
	virtual bool bendRay(const Ray &ray, glm::vec3 &color)
	{
		return false;
	}

	/** Function that returns the material struct of the object*/
	Material getMaterial()
	{
		return material;
	}
	/** Function that set the material
	 @param material A structure describing the material of the object
	*/
	void setMaterial(Material material)
	{
		this->material = material;
	}

	void setTransformation(glm::mat4 transformationMatrix)
	{
		this->transformationMatrix = transformationMatrix;
		this->inverseTransformationMatrix = glm::inverse(transformationMatrix);
		this->normalMatrix = glm::transpose(inverseTransformationMatrix);
	}
};

/**
 Implementation of the class Object for sphere shape.
 */
class Sphere : public Object
{
private:
	float radius;	  ///< Radius of the sphere
	glm::vec3 center; ///< Center of the sphere

public:
	/**
	 The constructor of the sphere
	 @param radius Radius of the sphere
	 @param center Center of the sphere
	 @param color Color of the sphere
	 */
	Sphere(float radius, glm::vec3 center, glm::vec3 color) : radius(radius), center(center)
	{
		this->color = color;
	}
	Sphere(float radius, glm::vec3 center, Material material) : radius(radius), center(center)
	{
		this->material = material;
	}
	/** Implementation of the intersection function*/
	Hit intersect(Ray ray)
	{

		Hit hit;
		hit.hit = false;

		glm::vec3 origin_sphere_vector = ray.origin - center;
		float a = glm::dot(ray.direction, ray.direction);
		float b = 2.0f * glm::dot(ray.direction, origin_sphere_vector);
		float c = glm::dot(origin_sphere_vector, origin_sphere_vector) - radius * radius;
		float delta = b * b - 4.0f * a * c;

		// No intersection
		if (delta < 0.0f)
			return hit;

		float t1 = (-b - sqrt(delta)) / (2.0f * a);
		float t2 = (-b + sqrt(delta)) / (2.0f * a);

		float t = INFINITY;

		if (t1 > FLT_EPSILON)
			t = t1;

		if (t2 > FLT_EPSILON && t2 < t)
			t = t2;

		// No intersection in front of the ray
		if (t == INFINITY)
			return hit;

		// Populate hit information
		hit.hit = true;
		hit.intersection = ray.origin + t * ray.direction;
		hit.normal = glm::normalize(hit.intersection - center);
		hit.distance = t;
		hit.object = this;

		return hit;
	}

	glm::vec2 getUVCoordinates(Hit hit)
	{

		glm::vec3 local = glm::normalize(glm::vec3(
			inverseTransformationMatrix * glm::vec4(hit.normal, 0.0f)));

		float theta = atan2(local.z, local.x);

		if (theta < 0.0f)
		{
			theta += M_TWO_PI;
		}

		float phi = std::asin(glm::clamp(local.y, -1.0f, 1.0f));

		return glm::vec2(theta * M_1_TWO_PI, phi * M_1_PI + 0.5);
	}

	glm::vec3 getMappedNormal(Hit hit, glm::vec2 uv)
	{
		if (material.normalMap == nullptr)
			return hit.normal;

		glm::vec3 N = hit.normal;

		// Same local frame as in getUVCoordinates
		glm::vec3 local = glm::normalize(glm::vec3(
			inverseTransformationMatrix * glm::vec4(N, 0.0f)));

		float theta = atan2(local.z, local.x);
		float phi = std::asin(glm::clamp(local.y, -1.0f, 1.0f));

		// Tangent: direction of increasing u (longitude), bitangent: direction of increasing v (latitude)
		glm::vec3 localT(-sin(theta), 0.0f, cos(theta));
		glm::vec3 localB(-sin(phi) * cos(theta), cos(phi), -sin(phi) * sin(theta));

		glm::vec3 T = glm::normalize(glm::vec3(transformationMatrix * glm::vec4(localT, 0.0f)));
		glm::vec3 B = glm::normalize(glm::vec3(transformationMatrix * glm::vec4(localB, 0.0f)));

		glm::vec3 n = 2.0f * sampleTexture(material.normalMap, uv) - 1.0f;

		// ImageReader stores row 0 at the bottom, so v grows upwards in the image,
		// the same way the green channel of the normal maps points
		return glm::normalize(n.x * T + n.y * B + n.z * N);
	}
};

/**
 Implementation of the class Object for the Plane.
 */
class Plane : public Object
{
private:
	glm::vec3 normal; ///< Normal of the Plane
	glm::vec3 center; ///< Center of the Plane
	glm::vec3 tangent;	 ///< Direction of increasing u on the plane
	glm::vec3 bitangent; ///< Direction of increasing v on the plane

	void computeTangentFrame()
	{
		if (abs(normal.y) > 0.99f)
		{
			// Horizontal plane (floor / ceiling): u along x, v along z
			tangent = glm::vec3(1, 0, 0);
			bitangent = glm::vec3(0, 0, 1);
		}
		else
		{
			// Any other plane (walls): u horizontal, v up along the plane
			tangent = glm::normalize(glm::cross(glm::vec3(0, 1, 0), normal));
			bitangent = glm::normalize(glm::cross(normal, tangent));
		}
	}

public:
	/**
	 The constructor of the plane
	 @param normal Normal of the plane
	 @param center Center of the plane
	 @param color Color of the plane
	 */
	Plane(glm::vec3 normal, glm::vec3 center, glm::vec3 color) : normal(glm::normalize(normal)), center(center)
	{
		this->color = color;
		computeTangentFrame();
	}
	Plane(glm::vec3 normal, glm::vec3 center, Material material) : normal(glm::normalize(normal)), center(center)
	{
		this->material = material;
		computeTangentFrame();
	}
	/** Implementation of the intersection function*/
	Hit intersect(Ray ray)
	{

		Hit hit;
		hit.hit = false;

		// (rayOrigin + tDirection - planeOrigin) * normal = 0
		// (Origin - planeOrigin) * normal + t(Direction * normal) = 0
		// t = (PlaneOrigin - Origin)*normal / Direction * normal
		float tScalar = glm::dot(this->center - ray.origin, this->normal) / glm::dot(glm::normalize(ray.direction), this->normal);
		if (tScalar > 0)
		{
			hit.hit = true;
			hit.intersection = ray.origin + ray.direction * tScalar;
			hit.distance = glm::distance(ray.origin, hit.intersection);
			hit.object = this;
			hit.normal = this->normal;
		}

		return hit;
	}

	glm::vec2 getUVCoordinates(Hit hit)
	{

		glm::vec3 coor = hit.intersection;

		return glm::vec2((glm::dot(coor, tangent) + 1) / 2, (glm::dot(coor, bitangent) + 1) / 2);
	}

	glm::vec3 getMappedNormal(Hit hit, glm::vec2 uv)
	{
		if (material.normalMap == nullptr)
			return hit.normal;

		glm::vec3 n = 2.0f * sampleTexture(material.normalMap, uv) - 1.0f;

		// Green channel points up in the image, and so does v: it goes along the bitangent
		return glm::normalize(n.x * tangent + n.y * bitangent + n.z * hit.normal);
	}
};

/**
 Implementation of the class Object for Cone shape.
 */
class Cone : public Object
{
public:
	/**
	 The constructor of the plane
	 @param color Color of the plane
	 */
	Cone(glm::vec3 color)
	{
		this->color = color;
	}
	Cone(Material material)
	{
		this->material = material;
	}
	/** Implementation of the intersection function*/
	Hit intersect(Ray ray)
	{

		Hit hit;
		hit.hit = false;

		glm::vec3 newOrigin = this->inverseTransformationMatrix * glm::vec4(ray.origin, 1.0);
		glm::vec3 newDirection = this->inverseTransformationMatrix * glm::vec4(ray.direction, 0.0);

		float a = pow(newDirection.x, 2) + pow(newDirection.z, 2) - pow(newDirection.y, 2);
		float b = 2 * newOrigin.x * newDirection.x + 2 * newOrigin.z * newDirection.z - 2 * newOrigin.y * newDirection.y;
		float c = pow(newOrigin.x, 2) + pow(newOrigin.z, 2) - pow(newOrigin.y, 2);
		float delta = pow(b, 2) - 4 * a * c;

		// no hit
		if (delta < 0)
		{
			return hit;
		}

		float t1 = (-b + sqrt(delta)) / (2 * a);
		float t2 = (-b - sqrt(delta)) / (2 * a);

		float t = INFINITY;

		glm::vec3 intersection1 = newOrigin + t1 * newDirection;
		glm::vec3 intersection2 = newOrigin + t2 * newDirection;

		if (intersection1.y > 0 && intersection1.y <= 1 && t1 > 1e-6f)
		{
			t = t1;
		}

		if (intersection2.y > 0 && intersection2.y <= 1 && t2 > 1e-6f && t2 < t)
		{
			t = t2;
		}

		// Bottom of cone is x**2 + z**2 < 1
		// 1 = newOrigin + t * newDirection.y
		// 1 - newOrigin / newDirection.y

		float tToYEqualsOne;
		bool hitsBottom = false;
		// Used AI to find this function
		if (glm::epsilonNotEqual(newDirection.y, 0.0f, 1e-6f))
		{
			tToYEqualsOne = (1 - newOrigin.y) / newDirection.y;
			glm::vec3 CoordinatesAtYEqualsOne = newOrigin + tToYEqualsOne * newDirection;
			hitsBottom = pow(CoordinatesAtYEqualsOne.x, 2) + pow(CoordinatesAtYEqualsOne.z, 2) < 1;
		}
		if (hitsBottom)
		{
			if (tToYEqualsOne > 0.0f && tToYEqualsOne < t)
			{
				t = tToYEqualsOne;
			}
			else
			{
				hitsBottom = false;
			}
		}

		if (t == INFINITY)
		{
			return hit;
		}

		glm::vec3 intersection = newOrigin + t * newDirection;

		glm::vec3 normal;
		if (!hitsBottom)
		{
			normal = glm::normalize(glm::vec3(intersection.x, -intersection.y, intersection.z));
		}
		else
		{
			normal = glm::vec3(0, 1, 0);
		}

		hit.normal = this->normalMatrix * glm::vec4(normal, 0);
		hit.normal = glm::normalize(hit.normal);
		hit.intersection = this->transformationMatrix * glm::vec4(intersection, 1);
		hit.distance = glm::distance(hit.intersection, ray.origin);
		hit.hit = true;
		hit.object = this;

		return hit;
	}

	glm::vec2 getUVCoordinates(Hit hit)
	{

		glm::vec3 local = glm::vec3(inverseTransformationMatrix * glm::vec4(hit.intersection, 1.0f));

		float theta = atan2(local.z, local.x);

		if (theta < 0.0f)
		{
			theta += M_TWO_PI;
		}

		return glm::vec2(theta * M_1_TWO_PI, local.y);
	}

	glm::vec3 getMappedNormal(Hit hit, glm::vec2 uv)
	{
		if (material.normalMap == nullptr)
			return hit.normal;

		glm::vec3 local = glm::vec3(
			inverseTransformationMatrix *
			glm::vec4(hit.intersection, 1.0f));

		glm::vec3 N = glm::normalize(glm::vec3(
			glm::transpose(transformationMatrix) *
			glm::vec4(hit.normal, 0.0f)));

		if (N.y > 0.99f)
			return hit.normal;

		float theta = atan2(local.z, local.x);

		glm::vec3 T = glm::normalize(glm::vec3(
			-sin(theta),
			0.0f,
			cos(theta)));

		glm::vec3 B = glm::normalize(glm::vec3(
			cos(theta),
			1.0f,
			sin(theta)));

		glm::vec3 n = sampleTexture(material.normalMap, uv);

		n = glm::normalize(2.0f * n - 1.0f);

		// 7. Transform from tangent space to local space
		glm::vec3 mappedNormal = glm::normalize(
			n.x * T +
			n.y * B +
			n.z * N);

		mappedNormal = glm::normalize(glm::vec3(
			normalMatrix * glm::vec4(mappedNormal, 0.0f)));

		return mappedNormal;
	}
};

class Triangle : public Object
{
private:
	glm::vec3 p1, p2, p3; // vertices of the triangle
	glm::vec3 normal;	  // normal of the triangle, used for flat shading
	glm::vec3 n1, n2, n3;
	bool hasVertexNormals = false;

public:
	Triangle(glm::vec3 p1, glm::vec3 p2, glm::vec3 p3) : p1(p1), p2(p2), p3(p3) {}
	Triangle(glm::vec3 p1, glm::vec3 p2, glm::vec3 p3, Material material) : p1(p1), p2(p2), p3(p3)
	{
		this->material = material;
	}
	Triangle(glm::vec3 p1, glm::vec3 p2, glm::vec3 p3,
			 glm::vec3 n1, glm::vec3 n2, glm::vec3 n3, Material material)
		: p1(p1), p2(p2), p3(p3), n1(n1), n2(n2), n3(n3), hasVertexNormals(true)
	{
		this->material = material;
	}
	Hit intersect(Ray ray)
	{

		Hit hit;
		hit.hit = false;

		vec3 AB = p2 - p1;
		vec3 AC = p3 - p1;

		vec3 s = ray.origin - p1;
		vec3 DirectionCrossAC = glm::cross(ray.direction, AC);
		float determinant = glm::dot(DirectionCrossAC, AB);
		if (abs(determinant) < FLT_EPSILON)
		{
			return hit;
		}

		float invDet = 1 / determinant;

		float deltaB = invDet * glm::dot(s, DirectionCrossAC);
		if (deltaB < 0.0f || deltaB > 1.0f)
		{
			return hit;
		}

		vec3 SCrossAB = glm::cross(s, AB);

		float deltaC = invDet * glm::dot(ray.direction, SCrossAB);
		if (deltaC < 0.0f || (deltaB + deltaC) > 1.0f)
		{
			return hit;
		}

		float t = invDet * glm::dot(AC, SCrossAB);

		if (t > FLT_EPSILON)
		{
			hit.hit = true;
			hit.object = this;
			hit.intersection = ray.origin + t * ray.direction;
			hit.distance = t;
			if (!hasVertexNormals)
			{
				hit.normal = glm::normalize(glm::cross(AB, AC));
			}
			else
			{
				float deltaA = 1.0f - deltaB - deltaC;
				vec3 interpolatedNormal = deltaA * n1 + deltaB * n2 + deltaC * n3;
				hit.normal = glm::normalize(interpolatedNormal);
			}

			return hit;
		}

		return hit;
	}

	glm::vec2 getUVCoordinates(Hit hit)
	{
		return glm::vec2(0);
	}
};

struct BoxHit
{
	bool hit;
	float distance;
};
class AABB
{
private:
	glm::vec3 a, b; // a is min, b is max

public:
	AABB(glm::vec3 a, glm::vec3 b) : a(a), b(b) {};
	BoxHit intersect(Ray ray)
	{
		float t_enter_x, t_exit_x, t_enter_y, t_exit_y, t_enter_z, t_exit_z, t0, t1;

		t0 = (a.x - ray.origin.x) / ray.direction.x;
		t1 = (b.x - ray.origin.x) / ray.direction.x;
		t_enter_x = min(t0, t1);
		t_exit_x = max(t0, t1);

		t0 = (a.y - ray.origin.y) / ray.direction.y;
		t1 = (b.y - ray.origin.y) / ray.direction.y;
		t_enter_y = min(t0, t1);
		t_exit_y = max(t0, t1);

		t0 = (a.z - ray.origin.z) / ray.direction.z;
		t1 = (b.z - ray.origin.z) / ray.direction.z;
		t_enter_z = min(t0, t1);
		t_exit_z = max(t0, t1);

		float t_enter = max(t_enter_x, max(t_enter_y, t_enter_z));
		float t_exit = min(t_exit_x, min(t_exit_y, t_exit_z));

		if (t_enter <= t_exit && t_exit > 0.0f)
		{
			return {true, max(0.0f, t_enter)};
		}
		else
		{
			return {false, 0};
		}
	}
};
struct AABB_Tree
{
	AABB *box;
	AABB_Tree *left = NULL, *right = NULL;
	vector<int> faces;
};

class Mesh : public Object
{
private:
	vector<glm::vec3> vertices;
	vector<glm::ivec3> faces;
	vector<glm::vec3> normals;
	vector<glm::ivec3> faces_n;
	vector<glm::vec2> uvs;		///< Texture coordinates from the file (vt)
	vector<glm::ivec3> faces_t; ///< For every face, the indices of the texture coordinates of its corners
	AABB_Tree *tree;
	void readMesh(const char *path)
	{
		std::ifstream file(path);
		if (!file.is_open())
		{
			std::cerr << "Failed to open OBJ file: " << path << '\n';
			return;
		}

		// Texture coordinates and normals are only used if every face has them
		bool allFacesHaveUVs = true;
		bool allFacesHaveNormals = true;

		// OBJ indices start at 1; negative ones count back from the last element read so far
		auto toIndex = [](const std::string &text, size_t count)
		{
			int index = std::stoi(text);
			return index < 0 ? (int)count + index : index - 1;
		};

		std::string line;
		while (std::getline(file, line))
		{
			if (line.empty())
				continue;

			std::stringstream ss(line);
			std::string prefix;
			ss >> prefix;

			if (prefix == "v")
			{
				glm::vec3 v;
				if (ss >> v.x >> v.y >> v.z)
				{
					this->vertices.push_back(v);
				}
			}
			else if (prefix == "vn")
			{
				glm::vec3 n;
				if (ss >> n.x >> n.y >> n.z)
				{
					this->normals.push_back(glm::normalize(n));
				}
			}
			else if (prefix == "vt")
			{
				glm::vec2 uv;
				if (ss >> uv.x >> uv.y)
				{
					this->uvs.push_back(uv);
				}
			}
			else if (prefix == "f")
			{
				// Corners of the face, each written as v, v/vt, v//vn or v/vt/vn
				vector<glm::ivec3> corners; // (vertex, texture coordinate, normal), -1 if missing
				std::string token;
				while (ss >> token)
				{
					glm::ivec3 corner(-1);
					size_t firstSlash = token.find('/');
					size_t secondSlash = firstSlash == std::string::npos ? std::string::npos : token.find('/', firstSlash + 1);

					corner.x = toIndex(token.substr(0, firstSlash), vertices.size());
					if (firstSlash != std::string::npos)
					{
						std::string uvText = token.substr(firstSlash + 1, secondSlash == std::string::npos ? std::string::npos : secondSlash - firstSlash - 1);
						if (!uvText.empty())
							corner.y = toIndex(uvText, uvs.size());
					}
					if (secondSlash != std::string::npos && secondSlash + 1 < token.length())
					{
						corner.z = toIndex(token.substr(secondSlash + 1), normals.size());
					}
					corners.push_back(corner);
				}

				// Faces with more than 3 corners (quads, polygons) are split into a fan of triangles
				for (size_t k = 1; k + 1 < corners.size(); k++)
				{
					const glm::ivec3 &c0 = corners[0];
					const glm::ivec3 &c1 = corners[k];
					const glm::ivec3 &c2 = corners[k + 1];

					this->faces.push_back(glm::ivec3(c0.x, c1.x, c2.x));
					this->faces_t.push_back(glm::ivec3(c0.y, c1.y, c2.y));
					this->faces_n.push_back(glm::ivec3(c0.z, c1.z, c2.z));

					if (c0.y < 0 || c1.y < 0 || c2.y < 0)
						allFacesHaveUVs = false;
					if (c0.z < 0 || c1.z < 0 || c2.z < 0)
						allFacesHaveNormals = false;
				}
			}
		}

		if (!allFacesHaveUVs)
		{
			faces_t.clear();
		}
		if (!allFacesHaveNormals)
		{
			// Smooth normals are computed later, in transform()
			faces_n.clear();
			normals.clear();
		}

		std::cout << "Loaded " << path << ": "
				  << vertices.size() << " vertices, "
				  << normals.size() << " normals, "
				  << (faces_t.empty() ? 0 : uvs.size()) << " texture coordinates, "
				  << faces.size() << " triangles." << std::endl;
	}
	void computeTree(AABB_Tree *node, vector<int> faces)
	{
		vec3 box_min(INFINITY);
		vec3 box_max(-INFINITY);
		for (size_t i = 0; i < faces.size(); i++)
		{
			int f_indx = faces[i];
			vec3 v1 = this->vertices[this->faces[f_indx].x];
			vec3 v2 = this->vertices[this->faces[f_indx].y];
			vec3 v3 = this->vertices[this->faces[f_indx].z];

			box_min = glm::min(box_min, v1);
			box_min = glm::min(box_min, v2);
			box_min = glm::min(box_min, v3);
			box_max = glm::max(box_max, v1);
			box_max = glm::max(box_max, v2);
			box_max = glm::max(box_max, v3);
		}
		node->box = new AABB(box_min, box_max);
		if (faces.size() <= 4)
		{
			node->faces = faces;
			return;
		}
		vec3 size = box_max - box_min;
		int axis = 0;
		if (size.y > size.x && size.y > size.z)
		{
			axis = 1;
		}
		else if (size.z > size.x && size.z > size.y)
		{
			axis = 2;
		}
		float mid = 0.5f * (box_max[axis] + box_min[axis]);

		vector<int> left_faces, right_faces;
		for (size_t i = 0; i < faces.size(); i++)
		{
			int f_indx = faces[i];
			vec3 v1 = this->vertices[this->faces[f_indx].x];
			vec3 v2 = this->vertices[this->faces[f_indx].y];
			vec3 v3 = this->vertices[this->faces[f_indx].z];
			vec3 center = (v1 + v2 + v3) / 3.0f;

			if (center[axis] < mid)
			{
				left_faces.push_back(f_indx);
			}
			else
			{
				right_faces.push_back(f_indx);
			}
		}
		if (left_faces.empty() || right_faces.empty())
		{
			left_faces.clear();
			right_faces.clear();
			for (size_t i = 0; i < faces.size(); i++)
			{
				int f_indx = faces[i];

				if (i < faces.size() / 2)
				{
					left_faces.push_back(f_indx);
				}
				else
				{
					right_faces.push_back(f_indx);
				}
			}
		}

		node->left = new AABB_Tree();
		node->right = new AABB_Tree();
		computeTree(node->left, left_faces);
		computeTree(node->right, right_faces);
	}

	/** Ray-triangle intersection (Moller-Trumbore) for one face; updates closest_hit if this face is nearer */
	void intersectFace(const Ray &ray, int f_idx, Hit &closest_hit)
	{
		const vec3 &p1 = vertices[faces[f_idx].x];
		const vec3 &p2 = vertices[faces[f_idx].y];
		const vec3 &p3 = vertices[faces[f_idx].z];

		vec3 AB = p2 - p1;
		vec3 AC = p3 - p1;

		vec3 DirectionCrossAC = glm::cross(ray.direction, AC);
		float determinant = glm::dot(DirectionCrossAC, AB);
		if (abs(determinant) < 1e-12f)
			return;

		float invDet = 1 / determinant;

		vec3 s = ray.origin - p1;
		float deltaB = invDet * glm::dot(s, DirectionCrossAC);
		if (deltaB < 0.0f || deltaB > 1.0f)
			return;

		vec3 SCrossAB = glm::cross(s, AB);
		float deltaC = invDet * glm::dot(ray.direction, SCrossAB);
		if (deltaC < 0.0f || (deltaB + deltaC) > 1.0f)
			return;

		float t = invDet * glm::dot(AC, SCrossAB);
		if (t <= 1e-4f || t >= closest_hit.distance)
			return;

		closest_hit.hit = true;
		closest_hit.object = this;
		closest_hit.distance = t;
		closest_hit.intersection = ray.origin + t * ray.direction;
		closest_hit.face = f_idx;

		if (!faces_n.empty())
		{
			float deltaA = 1.0f - deltaB - deltaC;
			closest_hit.normal = glm::normalize(deltaA * normals[faces_n[f_idx].x] +
												deltaB * normals[faces_n[f_idx].y] +
												deltaC * normals[faces_n[f_idx].z]);
		}
		else
		{
			closest_hit.normal = glm::normalize(glm::cross(AB, AC));
		}

		// Texture coordinates: interpolated between the three corners like the normal
		if (!faces_t.empty())
		{
			float deltaA = 1.0f - deltaB - deltaC;
			closest_hit.uv = deltaA * uvs[faces_t[f_idx].x] +
							 deltaB * uvs[faces_t[f_idx].y] +
							 deltaC * uvs[faces_t[f_idx].z];
		}
	}

	/**
	 Tree traversal. The nearer child is visited first, and a child whose box starts
	 further away than the closest hit found so far is skipped.
	 */
	void intersect(const Ray &ray, AABB_Tree *node, Hit &closest_hit)
	{
		if (node->left == NULL && node->right == NULL)
		{
			for (size_t i = 0; i < node->faces.size(); i++)
			{
				intersectFace(ray, node->faces[i], closest_hit);
			}
			return;
		}

		AABB_Tree *first = node->left;
		AABB_Tree *second = node->right;
		BoxHit firstHit = first->box->intersect(ray);
		BoxHit secondHit = second->box->intersect(ray);

		if (secondHit.hit && (!firstHit.hit || secondHit.distance < firstHit.distance))
		{
			swap(first, second);
			swap(firstHit, secondHit);
		}

		if (firstHit.hit && firstHit.distance < closest_hit.distance)
			intersect(ray, first, closest_hit);
		if (secondHit.hit && secondHit.distance < closest_hit.distance)
			intersect(ray, second, closest_hit);
	}

	/** Smooth per-vertex normals (area-weighted average of the adjacent faces), for files without normals */
	void computeSmoothNormals()
	{
		normals.assign(vertices.size(), vec3(0.0f));
		for (size_t i = 0; i < faces.size(); i++)
		{
			const glm::ivec3 &f = faces[i];
			vec3 faceNormal = glm::cross(vertices[f.y] - vertices[f.x], vertices[f.z] - vertices[f.x]);
			normals[f.x] += faceNormal;
			normals[f.y] += faceNormal;
			normals[f.z] += faceNormal;
		}
		for (size_t i = 0; i < normals.size(); i++)
		{
			float length = glm::length(normals[i]);
			normals[i] = length > 0.0f ? normals[i] / length : vec3(0, 1, 0);
		}
		faces_n = faces;
	}

public:
	Mesh(const char *path, Material material)
	{
		this->material = material;
		readMesh(path);
	}

	/** Bounding box of the mesh as it would be after applying `matrix` */
	void getBounds(glm::mat4 matrix, glm::vec3 &box_min, glm::vec3 &box_max)
	{
		box_min = vec3(INFINITY);
		box_max = vec3(-INFINITY);
		for (size_t i = 0; i < vertices.size(); i++)
		{
			vec3 v = matrix * vec4(vertices[i], 1);
			box_min = glm::min(box_min, v);
			box_max = glm::max(box_max, v);
		}
	}

	void transform(glm::mat4 matrix)
	{
		for (size_t i = 0; i < vertices.size(); i++)
		{
			vertices[i] = matrix * vec4(vertices[i], 1);
		}

		if (!normals.empty() && faces_n.size() == faces.size())
		{
			glm::mat4 normalTransform = glm::transpose(glm::inverse(matrix));
			for (size_t i = 0; i < normals.size(); i++)
			{
				normals[i] = glm::normalize(vec3(normalTransform * vec4(normals[i], 0)));
			}
		}
		else
		{
			computeSmoothNormals();
		}

		vector<int> all_faces;
		for (size_t i = 0; i < this->faces.size(); i++)
		{
			all_faces.push_back(i);
		}
		this->tree = new AABB_Tree();
		computeTree(this->tree, all_faces);
	}

	Hit intersect(Ray ray)
	{
		Hit closest_hit;
		closest_hit.hit = false;
		closest_hit.distance = INFINITY;

		if (tree != NULL && tree->box->intersect(ray).hit)
		{
			intersect(ray, tree, closest_hit);
		}
		return closest_hit;
	}

	// Texture coordinates come from the file (vt) and are interpolated in intersectFace;
	// meshes without them return (0, 0)
	glm::vec2 getUVCoordinates(Hit hit)
	{
		return hit.uv;
	}

	/**
	 Directions in which u and v grow across a triangle. Along the edges of the triangle both the
	 position and the texture coordinates change linearly, which gives two equations per direction:
	 edge1 = du1 * T + dv1 * B and edge2 = du2 * T + dv2 * B
	 @return false if the mesh has no texture coordinates or the triangle is degenerate in the texture
	 */
	bool getFaceTangents(int face, glm::vec3 &tangent, glm::vec3 &bitangent) const
	{
		if (faces_t.empty() || face < 0)
			return false;

		glm::vec3 edge1 = vertices[faces[face].y] - vertices[faces[face].x];
		glm::vec3 edge2 = vertices[faces[face].z] - vertices[faces[face].x];
		glm::vec2 uv1 = uvs[faces_t[face].y] - uvs[faces_t[face].x];
		glm::vec2 uv2 = uvs[faces_t[face].z] - uvs[faces_t[face].x];

		float determinant = uv1.x * uv2.y - uv2.x * uv1.y;
		if (abs(determinant) < 1e-14f)
			return false;

		tangent = (edge1 * uv2.y - edge2 * uv1.y) / determinant;
		bitangent = (edge2 * uv1.x - edge1 * uv2.x) / determinant;
		return true;
	}

	/** Normal mapping on a mesh: needs texture coordinates in the file */
	glm::vec3 getMappedNormal(Hit hit, glm::vec2 uv)
	{
		glm::vec3 tangent, bitangent;
		if (material.normalMap == nullptr || !getFaceTangents(hit.face, tangent, bitangent))
			return hit.normal;
		return applyNormalMap(material.normalMap, uv, hit.normal, tangent, bitangent);
	}
};

/**
 Light class
 */
class Light
{
public:
	glm::vec3 position; ///< Position of the light source
	glm::vec3 color;	///< Color/intentisty of the light source
	Light(glm::vec3 position) : position(position)
	{
		color = glm::vec3(1.0);
	}
	float radius = 0.0f; ///< Size of the light source: 0 is a point light (hard shadows), bigger gives softer shadows
	/// How quickly the light gets weaker with distance: the distance is multiplied by this number before
	/// the attenuation is computed. 0 is a star so far away that everything in the scene is practically
	/// at the same distance from it; values above 1 give a small lamp that only lights its surroundings
	float falloff = 1.0f;
	Light(glm::vec3 position, glm::vec3 color) : position(position), color(color)
	{
	}
	Light(glm::vec3 position, glm::vec3 color, float radius) : position(position), color(color), radius(radius)
	{
	}
};

/**
 Stochastic ray tracing: every pixel is sampled with SAMPLES_PER_AXIS x SAMPLES_PER_AXIS rays.
 The pixel is split into a grid and each ray goes through a random point of its own cell
 (stratified jittering), which gives anti-aliasing. Each of those rays also looks at a different
 random point of every light, which gives soft shadows.
 With 1 the renderer shoots one ray through the pixel centre and lights are points, as before.
 Render time grows with the square of this number.
 */
int SAMPLES_PER_AXIS = 3;

/// Random numbers: one generator per thread, so that threads do not share state
std::atomic<unsigned int> randomSeedCounter(1);
thread_local std::mt19937 randomGenerator(7919u * randomSeedCounter++);

/** Uniform random number in [0, 1) */
float randomFloat()
{
	return (randomGenerator() >> 8) * (1.0f / 16777216.0f);
}

/// Cell of the light that the current pixel sample looks at. The main loop gives every sample
/// of a pixel a different cell, so the samples of one pixel cover the whole light evenly.
thread_local int lightSampleCell = 0;

/**
 Picks the point of the light that the current sample uses for its shadow ray
 @param light The light source
 @param toLight Normalized direction from the shaded point to the centre of the light
 @return A random point on the disc of the light that faces the shaded point, or its centre for point lights
 */
glm::vec3 sampleLightPoint(Light *light, glm::vec3 toLight)
{
	if (light->radius <= 0.0f || SAMPLES_PER_AXIS <= 1)
		return light->position;

	// Random point inside the cell of the unit square assigned to this sample
	float u = (lightSampleCell % SAMPLES_PER_AXIS + randomFloat()) / SAMPLES_PER_AXIS;
	float v = (lightSampleCell / SAMPLES_PER_AXIS + randomFloat()) / SAMPLES_PER_AXIS;

	// Unit square -> disc with uniform density
	float r = light->radius * sqrt(u);
	float phi = M_TWO_PI * v;

	// Two axes perpendicular to the direction towards the light
	glm::vec3 helper = abs(toLight.y) < 0.9f ? glm::vec3(0, 1, 0) : glm::vec3(1, 0, 0);
	glm::vec3 axisA = glm::normalize(glm::cross(helper, toLight));
	glm::vec3 axisB = glm::cross(toLight, axisA);

	return light->position + r * (cos(phi) * axisA + sin(phi) * axisB);
}

glm::vec3 toneMapping(glm::vec3 intensity)
{
	float alpha = 1.0f;
	float beta = 0.9f;
	intensity = alpha * glm::pow(glm::max(intensity, glm::vec3(0.0f)), glm::vec3(beta));

	intensity = glm::clamp(intensity, glm::vec3(0.0f), glm::vec3(1.0f));

	float gamma = 2.2f;
	return glm::pow(intensity, glm::vec3(1.0f / gamma));
}

vector<Light *> lights; ///< A list of lights in the scene
glm::vec3 ambient_light(0.1f);
vector<Object *> objects; ///< A list of all objects in the scene

ImageReader *environmentMap = nullptr; ///< Equirectangular (latitude-longitude) image seen by rays that leave the scene
float environmentIntensity = 1.0f;	   ///< Brightness multiplier of the environment
float environmentRotation = 0.0f;	   ///< Rotation of the environment around the y axis, in turns (0..1)
/// Upper limit for environment values. Lamps and windows in HDR images are many times brighter than white;
/// with one ray per pixel, their reflections in finely detailed surfaces show up as isolated white pixels.
/// 1.0 is what the final image can display anyway, so the directly visible background does not change.
float environmentMaxValue = 1.0f;
/// Rotation applied to a direction before the lookup, to turn the environment any way (tilts the band of the Milky Way)
glm::mat3 environmentOrientation(1.0f);

/**
 * Looks up the environment map in a given direction, with bilinear filtering
 * @param direction Direction of the ray leaving the scene
 * @return Linear colour of the environment, black if there is no environment map
 */
glm::vec3 sampleEnvironment(glm::vec3 direction)
{
	if (environmentMap == nullptr)
		return glm::vec3(0.0f);

	direction = environmentOrientation * glm::normalize(direction);

	// Longitude around the y axis (+z in the centre of the image) and latitude (v = 0 at the bottom)
	float u = atan2(direction.x, direction.z) * M_1_TWO_PI + 0.5f + environmentRotation;
	float v = asin(glm::clamp(direction.y, -1.0f, 1.0f)) * M_1_PI + 0.5f;
	u -= floor(u);

	int W = environmentMap->width();
	int H = environmentMap->height();

	float x = u * W - 0.5f;
	float y = v * H - 0.5f;
	int i0 = (int)floor(x);
	int j0 = (int)floor(y);
	float fx = x - i0;
	float fy = y - j0;

	// Wrap around horizontally, clamp at the poles
	int iA = ((i0 % W) + W) % W;
	int iB = (iA + 1) % W;
	int jA = glm::clamp(j0, 0, H - 1);
	int jB = glm::clamp(j0 + 1, 0, H - 1);

	glm::vec3 bottom = glm::mix(environmentMap->getPixel(iA, jA), environmentMap->getPixel(iB, jA), fx);
	glm::vec3 top = glm::mix(environmentMap->getPixel(iA, jB), environmentMap->getPixel(iB, jB), fx);
	glm::vec3 color = glm::mix(bottom, top, fy);

	// Gamma decoding
	if (!environmentMap->isHDR())
		color = glm::pow(color, glm::vec3(2.2f));

	return glm::min(color * environmentIntensity, glm::vec3(environmentMaxValue));
}

/**
 Perlin noise: a smooth pseudo-random function of a 3D point.
 Space is divided into unit cubes. Every cube corner gets a pseudo-random gradient direction
 (chosen through a permutation table, so the same corner always gets the same one). The value
 at a point is the smooth interpolation of the 8 corner contributions, where each contribution
 is the dot product of the corner gradient with the vector from that corner to the point.
 */
class PerlinNoise
{
private:
	int permutation[512]; ///< Random permutation of 0..255, stored twice to avoid wrapping indices

	/** Smooth step 6t^5 - 15t^4 + 10t^3: its first and second derivatives are 0 at t = 0 and t = 1 */
	static float fade(float t)
	{
		return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
	}

	/** Dot product of (x, y, z) with one of 12 gradient directions (the edges of a cube), chosen by the hash */
	static float gradient(int hash, float x, float y, float z)
	{
		int h = hash & 15;
		float u = h < 8 ? x : y;
		float v = h < 4 ? y : (h == 12 || h == 14 ? x : z);
		return ((h & 1) == 0 ? u : -u) + ((h & 2) == 0 ? v : -v);
	}

public:
	PerlinNoise(unsigned int seed = 2024)
	{
		std::iota(permutation, permutation + 256, 0);
		std::mt19937 generator(seed);
		std::shuffle(permutation, permutation + 256, generator);
		for (int i = 0; i < 256; i++)
			permutation[256 + i] = permutation[i];
	}

	/** Noise value at a point, roughly in [-1, 1]; it is 0 at every point with integer coordinates */
	float noise(glm::vec3 p) const
	{
		glm::vec3 cell = glm::floor(p);
		// Corner of the cube that contains the point
		int X = (int)cell.x & 255;
		int Y = (int)cell.y & 255;
		int Z = (int)cell.z & 255;
		// Position of the point inside the cube
		float x = p.x - cell.x;
		float y = p.y - cell.y;
		float z = p.z - cell.z;

		float u = fade(x);
		float v = fade(y);
		float w = fade(z);

		// Hashes of the 8 corners
		int A = permutation[X] + Y;
		int AA = permutation[A] + Z;
		int AB = permutation[A + 1] + Z;
		int B = permutation[X + 1] + Y;
		int BA = permutation[B] + Z;
		int BB = permutation[B + 1] + Z;

		// Interpolate the corner contributions along x, then y, then z
		float x00 = glm::mix(gradient(permutation[AA], x, y, z), gradient(permutation[BA], x - 1, y, z), u);
		float x10 = glm::mix(gradient(permutation[AB], x, y - 1, z), gradient(permutation[BB], x - 1, y - 1, z), u);
		float x01 = glm::mix(gradient(permutation[AA + 1], x, y, z - 1), gradient(permutation[BA + 1], x - 1, y, z - 1), u);
		float x11 = glm::mix(gradient(permutation[AB + 1], x, y - 1, z - 1), gradient(permutation[BB + 1], x - 1, y - 1, z - 1), u);

		return glm::mix(glm::mix(x00, x10, v), glm::mix(x01, x11, v), w);
	}

	/** Turbulence: sum of |noise| over several octaves, each with double the frequency and half the amplitude */
	float turbulence(glm::vec3 p, int octaves) const
	{
		float sum = 0.0f;
		float frequency = 1.0f;
		for (int i = 0; i < octaves; i++)
		{
			sum += abs(noise(p * frequency)) / frequency;
			frequency *= 2.0f;
		}
		return sum;
	}
};

const PerlinNoise perlin;

/**
 Marble: parallel stripes (a sine along a diagonal) whose phase is pushed around by turbulence,
 which turns the straight stripes into veins
 @return Colour of the marble at the given point
 */
glm::vec3 marbleColor(glm::vec3 point, const Material &material)
{
	glm::vec3 p = point * material.noiseScale;
	float stripes = sin((p.x + 0.6f * p.y + 0.3f * p.z) * (float)M_PI + 6.0f * perlin.turbulence(p, 5));
	float t = 0.5f + 0.5f * stripes;
	// Keep the veins thin: most of the stone has the base colour
	t = pow(t, material.noiseVeins);
	return glm::mix(material.noiseColor, material.diffuse, t);
}

/**
 Bumps: treats the noise as a height field and tilts the normal against its slope
 @return The perturbed normal
 */
glm::vec3 noiseBumpNormal(glm::vec3 point, glm::vec3 normal, const Material &material)
{
	glm::vec3 p = point * material.noiseScale;
	const float step = 0.01f;

	// Gradient of the noise by finite differences
	float center = perlin.noise(p);
	glm::vec3 slope(
		perlin.noise(p + glm::vec3(step, 0, 0)) - center,
		perlin.noise(p + glm::vec3(0, step, 0)) - center,
		perlin.noise(p + glm::vec3(0, 0, step)) - center);
	slope /= step;

	// Only the part of the slope along the surface tilts the normal
	slope -= glm::dot(slope, normal) * normal;
	return glm::normalize(normal - material.noiseBump * slope);
}

// Defined further down; the black hole needs them to continue a ray after bending it
Hit findClosestHit(const Ray &ray);
glm::vec3 shade(Ray ray, Hit closest_hit);
glm::vec3 trace_ray(Ray ray);

/**
 Box: the cube [-1, 1]^3 in its own space, placed in the scene by its transformation matrix
 (scaling gives its size, then rotation and translation)
 */
class Box : public Object
{
private:
	/** Axes of the box (in its own space) along which u and v grow on the side that contains the point */
	void sideAxes(glm::vec3 local, int &uAxis, int &vAxis)
	{
		glm::vec3 a = glm::abs(local);
		if (a.x >= a.y && a.x >= a.z)
		{
			uAxis = 2;
			vAxis = 1;
		}
		else if (a.y >= a.z)
		{
			uAxis = 0;
			vAxis = 2;
		}
		else
		{
			uAxis = 0;
			vAxis = 1;
		}
	}

public:
	Box(Material material, glm::mat4 matrix)
	{
		this->material = material;
		setTransformation(matrix);
	}

	Hit intersect(Ray ray)
	{
		Hit hit;
		hit.hit = false;

		// The ray in the space of the box. The direction is not normalized there, so the
		// ray parameter t is the same distance as in the scene
		glm::vec3 origin = inverseTransformationMatrix * glm::vec4(ray.origin, 1.0f);
		glm::vec3 direction = inverseTransformationMatrix * glm::vec4(ray.direction, 0.0f);

		// Slab test: the ray is inside the box between its last entry and its first exit
		float tEnter = -INFINITY, tExit = INFINITY;
		int enterAxis = 0, exitAxis = 0;
		for (int axis = 0; axis < 3; axis++)
		{
			float t0 = (-1.0f - origin[axis]) / direction[axis];
			float t1 = (1.0f - origin[axis]) / direction[axis];
			if (t0 > t1)
				swap(t0, t1);
			if (t0 > tEnter)
			{
				tEnter = t0;
				enterAxis = axis;
			}
			if (t1 < tExit)
			{
				tExit = t1;
				exitAxis = axis;
			}
		}
		if (!(tEnter <= tExit) || tExit < 1e-4f)
			return hit;

		float t = tEnter;
		int axis = enterAxis;
		if (t < 1e-4f) // the ray starts inside the box: it hits the wall through which it leaves
		{
			t = tExit;
			axis = exitAxis;
		}

		glm::vec3 local = origin + t * direction;
		glm::vec3 normal(0.0f);
		normal[axis] = local[axis] > 0.0f ? 1.0f : -1.0f;

		hit.hit = true;
		hit.object = this;
		hit.distance = t;
		hit.intersection = ray.origin + t * ray.direction;
		hit.normal = glm::normalize(glm::vec3(normalMatrix * glm::vec4(normal, 0.0f)));
		return hit;
	}

	// Flat projection on the side that was hit, measured in scene units so that the
	// texture is not stretched when the box is not a cube
	glm::vec2 getUVCoordinates(Hit hit)
	{
		glm::vec3 local = inverseTransformationMatrix * glm::vec4(hit.intersection, 1.0f);
		int uAxis, vAxis;
		sideAxes(local, uAxis, vAxis);
		return glm::vec2(local[uAxis] * glm::length(glm::vec3(transformationMatrix[uAxis])),
						 local[vAxis] * glm::length(glm::vec3(transformationMatrix[vAxis]))) *
			   0.5f;
	}

	glm::vec3 getMappedNormal(Hit hit, glm::vec2 uv)
	{
		if (material.normalMap == nullptr)
			return hit.normal;

		glm::vec3 local = inverseTransformationMatrix * glm::vec4(hit.intersection, 1.0f);
		int uAxis, vAxis;
		sideAxes(local, uAxis, vAxis);
		return applyNormalMap(material.normalMap, uv, hit.normal,
							  glm::vec3(transformationMatrix[uAxis]), glm::vec3(transformationMatrix[vAxis]));
	}
};

/**
 The squares of one colour of a chessboard. In its own space the board is the square
 [-4, 4] x [-4, 4] of the plane y = 0, made of 8 x 8 unit squares. One object holds only the
 squares of one colour, so two of them with different materials make the whole board.
 */
class CheckerSquares : public Object
{
private:
	int parity; ///< 0: the squares where column + row is even (the corner square a1 is one of them), 1: the others

public:
	CheckerSquares(int parity, Material material, glm::mat4 matrix) : parity(parity)
	{
		this->material = material;
		setTransformation(matrix);
	}

	Hit intersect(Ray ray)
	{
		Hit hit;
		hit.hit = false;

		glm::vec3 origin = inverseTransformationMatrix * glm::vec4(ray.origin, 1.0f);
		glm::vec3 direction = inverseTransformationMatrix * glm::vec4(ray.direction, 0.0f);

		if (abs(direction.y) < 1e-9f)
			return hit;
		float t = -origin.y / direction.y;
		if (t < 1e-4f)
			return hit;

		glm::vec3 local = origin + t * direction;
		if (abs(local.x) >= 4.0f || abs(local.z) >= 4.0f)
			return hit;

		int column = (int)floor(local.x + 4.0f);
		int row = (int)floor(local.z + 4.0f);
		if (((column + row) & 1) != parity)
			return hit;

		hit.hit = true;
		hit.object = this;
		hit.distance = t;
		hit.intersection = ray.origin + t * ray.direction;
		hit.normal = glm::normalize(glm::vec3(normalMatrix * glm::vec4(0.0f, 1.0f, 0.0f, 0.0f)));
		return hit;
	}

	glm::vec2 getUVCoordinates(Hit hit)
	{
		glm::vec3 local = inverseTransformationMatrix * glm::vec4(hit.intersection, 1.0f);
		return glm::vec2((local.x + 4.0f) / 8.0f, (local.z + 4.0f) / 8.0f);
	}

	glm::vec3 getMappedNormal(Hit hit, glm::vec2 uv)
	{
		if (material.normalMap == nullptr)
			return hit.normal;
		// u grows along the x axis of the board and v along its z axis
		return applyNormalMap(material.normalMap, uv, hit.normal,
							  glm::vec3(transformationMatrix[0]), glm::vec3(transformationMatrix[2]));
	}
};

/** Streaks of the gas disc around the black hole: Perlin turbulence stretched around the disc */
float discStreaks(float u, float angle)
{
	// The angle enters through its cosine and sine, so the pattern has no seam. The radial direction
	// is sampled much faster than the angular one, which stretches the features into arcs
	glm::vec3 p(u * 9.0f, cos(angle) * 1.6f, sin(angle) * 1.6f);
	return perlin.turbulence(p, 4);
}

/** How solid the gas disc is at a point (0..1): it fades out at both edges and is patchy in between */
float discOpacity(float u, float angle)
{
	float edges = glm::smoothstep(0.0f, 0.05f, u) * (1.0f - glm::smoothstep(0.45f, 1.0f, u));
	return glm::clamp(edges * (0.85f + 1.6f * discStreaks(u, angle)), 0.0f, 1.0f);
}

/** Light given off by the gas disc: white-hot next to the hole, orange further out, dark red at the rim */
glm::vec3 discEmission(float u, float angle)
{
	glm::vec3 hot(1.0f, 0.93f, 0.8f), warm(1.0f, 0.5f, 0.12f), cool(0.45f, 0.08f, 0.02f);
	glm::vec3 color = u < 0.35f ? glm::mix(hot, warm, u / 0.35f) : glm::mix(warm, cool, (u - 0.35f) / 0.65f);
	float brightness = pow(1.0f - u, 1.5f) * (0.5f + 1.2f * discStreaks(u * 1.7f + 3.0f, angle));
	// The gas turns around the hole: the side that moves towards the viewer looks brighter than the other
	brightness *= 1.0f + 0.55f * cos(angle);
	return color * brightness;
}

/**
 Flat ring. In its own space it lies in the plane y = 0, between the radii `innerRadius` and 1.
 u runs from the inner to the outer edge, v goes around the ring.
 Transparency (the material's opacityMap, or the noise of the gas disc) is stochastic: a ray passes
 through with probability 1 - opacity. With several samples per pixel this averages to a partly
 transparent ring. Shadow rays get the same treatment, so the shadow of the ring is partly transparent too.
 */
class Ring : public Object
{
private:
	float innerRadius;

public:
	Ring(float innerRadius, Material material, glm::mat4 matrix) : innerRadius(innerRadius)
	{
		this->material = material;
		setTransformation(matrix);
	}

	Hit intersect(Ray ray)
	{
		Hit hit;
		hit.hit = false;

		glm::vec3 origin = inverseTransformationMatrix * glm::vec4(ray.origin, 1.0f);
		glm::vec3 direction = inverseTransformationMatrix * glm::vec4(ray.direction, 0.0f);

		if (abs(direction.y) < 1e-12f)
			return hit;
		float t = -origin.y / direction.y;
		if (t < 1e-4f)
			return hit;

		glm::vec3 local = origin + t * direction;
		float radius = glm::length(glm::vec2(local.x, local.z));
		if (radius > 1.0f || radius < innerRadius)
			return hit;

		float u = (radius - innerRadius) / (1.0f - innerRadius);
		float opacity = 1.0f;
		if (material.opacityMap != nullptr)
			opacity = sampleTexture(material.opacityMap, glm::vec2(u, 0.5f)).r;
		if (material.noiseDisc)
			opacity = discOpacity(u, atan2(local.z, local.x));
		if (opacity < 1.0f && randomFloat() >= opacity)
			return hit;

		// The ring is seen from both sides: the normal points to the side the ray comes from
		glm::vec3 normal(0.0f, direction.y > 0.0f ? -1.0f : 1.0f, 0.0f);

		hit.hit = true;
		hit.object = this;
		hit.distance = t;
		hit.intersection = ray.origin + t * ray.direction;
		hit.normal = glm::normalize(glm::vec3(normalMatrix * glm::vec4(normal, 0.0f)));
		return hit;
	}

	glm::vec2 getUVCoordinates(Hit hit)
	{
		glm::vec3 local = inverseTransformationMatrix * glm::vec4(hit.intersection, 1.0f);
		float radius = glm::length(glm::vec2(local.x, local.z));
		float angle = atan2(local.z, local.x);
		if (angle < 0.0f)
			angle += M_TWO_PI;
		float u = glm::clamp((radius - innerRadius) / (1.0f - innerRadius), 0.0f, 0.999f);
		return glm::vec2(u, glm::min(angle * (float)M_1_TWO_PI, 0.999f));
	}
};

/**
 A placed copy of a mesh. The mesh keeps its triangles and its tree; the instance only adds a
 transformation and a material. The same mesh can then appear many times (all the pawns, all the
 rocks) without being loaded or stored again. A ray is moved into the space of the mesh, intersected
 there, and the hit is moved back into the scene.
 */
class MeshInstance : public Object
{
private:
	Mesh *mesh;

public:
	MeshInstance(Mesh *mesh, Material material, glm::mat4 matrix) : mesh(mesh)
	{
		this->material = material;
		setTransformation(matrix);
	}

	Hit intersect(Ray ray)
	{
		// The direction is not normalized in the space of the mesh, so the ray parameter
		// (hit.distance) is the same distance as in the scene
		Ray localRay(glm::vec3(inverseTransformationMatrix * glm::vec4(ray.origin, 1.0f)),
					 glm::vec3(inverseTransformationMatrix * glm::vec4(ray.direction, 0.0f)));
		Hit hit = mesh->intersect(localRay);
		if (hit.hit)
		{
			hit.object = this;
			hit.intersection = ray.origin + hit.distance * ray.direction;
			hit.normal = glm::normalize(glm::vec3(normalMatrix * glm::vec4(hit.normal, 0.0f)));
		}
		return hit;
	}

	glm::vec2 getUVCoordinates(Hit hit)
	{
		return hit.uv;
	}

	glm::vec3 getMappedNormal(Hit hit, glm::vec2 uv)
	{
		glm::vec3 tangent, bitangent;
		if (material.normalMap == nullptr || !mesh->getFaceTangents(hit.face, tangent, bitangent))
			return hit.normal;

		// The tangents are directions on the surface of the mesh: they move into the scene like its edges
		tangent = glm::vec3(transformationMatrix * glm::vec4(tangent, 0.0f));
		bitangent = glm::vec3(transformationMatrix * glm::vec4(bitangent, 0.0f));
		return applyNormalMap(material.normalMap, uv, hit.normal, tangent, bitangent);
	}
};

/**
 Black hole. Light that passes a heavy mass is bent towards it. An exact renderer would follow the
 curved path step by step; here every ray is bent once, at the point where it passes closest to the hole:
 - a ray that passes closer than the shadow radius falls in, and the pixel is black
 - any other ray turns towards the hole by the angle 2 * rs / b, the formula for weak bending
   (rs = Schwarzschild radius, b = closest distance). The angle is faded smoothly to zero at the edge
   of the sphere of influence, so that sphere leaves no visible seam in the stars behind it.
 The object itself is only the sphere of influence: rays that enter it are bent by bendRay().
 */
class GravityLens : public Object
{
private:
	glm::vec3 center;
	float schwarzschildRadius;
	float influenceRadius;

public:
	glm::vec3 photonRingColor = glm::vec3(1.3f, 0.9f, 0.55f); ///< Glow of the thin ring of light just outside the shadow

	GravityLens(glm::vec3 center, float schwarzschildRadius, float influenceRadius)
		: center(center), schwarzschildRadius(schwarzschildRadius), influenceRadius(influenceRadius)
	{
		material.castsShadow = false;
	}

	/** Point where a ray coming from outside enters the sphere of influence */
	Hit intersect(Ray ray)
	{
		Hit hit;
		hit.hit = false;

		glm::vec3 toOrigin = ray.origin - center;
		float b = glm::dot(toOrigin, ray.direction);
		float c = glm::dot(toOrigin, toOrigin) - influenceRadius * influenceRadius;
		if (c <= 0.0f) // rays that start inside are left alone
			return hit;
		float delta = b * b - c;
		if (delta < 0.0f)
			return hit;
		float t = -b - sqrt(delta);
		if (t <= 0.0f)
			return hit;

		hit.hit = true;
		hit.object = this;
		hit.distance = t;
		hit.intersection = ray.origin + t * ray.direction;
		hit.normal = glm::normalize(hit.intersection - center);
		return hit;
	}

	glm::vec2 getUVCoordinates(Hit hit)
	{
		return glm::vec2(0.0f);
	}

	bool bendRay(const Ray &ray, glm::vec3 &color)
	{
		// The same ray, but one that no longer sees the sphere of influence
		Ray straight(ray.origin, ray.direction, ray.recursionDepth);
		straight.comingFromMaterial = ray.comingFromMaterial;
		straight.ignoredObject = this;

		// Whatever the ray meets before its closest point to the hole is seen as usual
		// (the near half of the gas disc passes in front of the hole)
		float closestApproach = glm::dot(center - ray.origin, ray.direction);
		Hit front = findClosestHit(straight);
		if (front.hit && front.distance < closestApproach)
		{
			color = shade(straight, front);
			return true;
		}

		glm::vec3 nearest = ray.origin + closestApproach * ray.direction;
		glm::vec3 toCenter = center - nearest;
		float b = glm::length(toCenter);

		// Too close: the light falls into the hole
		float shadowRadius = 2.6f * schwarzschildRadius;
		if (b < shadowRadius)
		{
			color = glm::vec3(0.0f);
			return true;
		}

		float fade = 1.0f - (b * b) / (influenceRadius * influenceRadius);
		float angle = 2.0f * schwarzschildRadius / b * fade * fade;
		glm::vec3 direction = glm::normalize(cos(angle) * ray.direction + sin(angle) * toCenter / b);

		Ray bent(nearest, direction, ray.recursionDepth);
		bent.comingFromMaterial = ray.comingFromMaterial;
		bent.ignoredObject = this;

		float ring = (b - shadowRadius) / (0.05f * shadowRadius);
		color = trace_ray(bent) + photonRingColor * exp(-ring * ring);
		return true;
	}
};

/**
 * Functions that computes if a ray intersects with an object that isnt light source return true, else false
 * @param ray Ray that is checked if blocked by an object
 * @return per-channel shadow coefficient between 0 and 1. 0 means path is totally blocked, 1 means not blocked at all
 */
glm::vec3 getShadow(Ray ray, float distance)
{
	glm::vec3 coeff(1.0f);
	for (size_t i = 0; i < objects.size(); i++)
	{
		if (!objects[i]->material.castsShadow)
			continue;

		Hit hit = objects[i]->intersect(ray);
		if (hit.hit == true && hit.distance > 0.0001f && hit.distance < distance) // avoid same object intersection
		{
			if (!hit.object->material.refracts)
			{
				return glm::vec3(0.0f);
			}

			Object *hitObj = hit.object;
			Ray reverseRay = Ray(ray.origin + distance * ray.direction, -1.0f * ray.direction);
			Hit otherHit = hitObj->intersect(reverseRay);
			if (!otherHit.hit)
			{
				continue;
			}
			float insideDistance = glm::distance(hit.intersection, otherHit.intersection);
			// A light inside the object: the ray coming back from it meets the surface from within,
			// and the path through the object is the part from that surface to the light
			if (glm::dot(reverseRay.direction, otherHit.normal) > 0.0f)
				insideDistance = otherHit.distance;
			coeff *= glm::exp(-hit.object->material.absorption * insideDistance);
		}
	}
	return coeff;
}

const float SECONDARY_RAY_COEFF = 0.001f;

/** Function for computing color of an object according to the Phong Model
 @param point A point belonging to the object for which the color is computer
 @param normal A normal vector the the point
 @param view_direction A normalized direction from the point to the viewer/camera
 @param material A material structure representing the material of the object
 @param ray the ray that intersected at point
 @param hit the hit object at intersection
*/
glm::vec3 PhongModel(glm::vec3 point, glm::vec3 normal, glm::vec3 view_direction, Material material, Hit hit)
{

	glm::vec3 color(0.0);

	glm::vec3 ambientColor = material.ambient;
	glm::vec3 diffuseColor = material.diffuse;

	glm::vec3 geometricNormal = normal;
	glm::vec3 shadingNormal = normal;

	glm::vec2 uv(0.0f);

	if (material.texture != nullptr ||
		material.normalMap != nullptr ||
		material.ambientOcclusionMap != nullptr ||
		material.roughnessMap != nullptr ||
		material.noiseDisc)
	{
		uv = hit.object->getUVCoordinates(hit);

		// Scale and wrap texture coordinates
		uv = glm::fract(uv * material.textureScaling);
	}

	if (material.texture != nullptr)
	{
		diffuseColor = sampleTexture(material.texture, uv);
		// Gamma decoding
		if (!material.texture->isHDR())
			diffuseColor = glm::pow(diffuseColor, glm::vec3(2.2f));
		// The diffuse colour of the material tints the texture (white, the default, leaves it unchanged)
		diffuseColor *= material.diffuse;
		ambientColor = diffuseColor;
	}

	if (material.normalMap != nullptr)
	{
		shadingNormal = hit.object->getMappedNormal(hit, uv);
	}

	// Procedural textures from Perlin noise, evaluated at the 3D position of the point
	if (material.noiseMarble)
	{
		diffuseColor = marbleColor(point, material);
		ambientColor = diffuseColor;
	}
	if (material.noiseBump > 0.0f)
	{
		shadingNormal = noiseBumpNormal(point, shadingNormal, material);
	}
	float ao = 1.0f;

	if (material.ambientOcclusionMap != nullptr)
	{
		ao = sampleTexture(material.ambientOcclusionMap, uv).r;
	}

	color += ambientColor * ambient_light * ao;

	float shininess = material.shininess;

	if (material.roughnessMap != nullptr)
	{
		float r = sampleTexture(material.roughnessMap, uv).r;

		r = glm::clamp(r, 0.05f, 1.0f);

		shininess = 0.5f / pow(r, 4.0f) - 0.5f;
	}

	// Surfaces that only give off light (no diffuse and no specular part) do not need the lights at all
	bool usesLights = glm::dot(diffuseColor + material.specular, glm::vec3(1.0f)) > 0.0f;

	for (Light *light : lights)
	{
		if (!usesLights)
			break;

		glm::vec3 lightPointVector = light->position - point;
		glm::vec3 normalLight = glm::normalize(lightPointVector);

		float distance = glm::distance(light->position, point) * light->falloff;

		float a1 = 1.0f;
		float a2 = 0.08f;
		float a3 = 0.03f;

		float attenuation = 1.0f / (a1 + a2 * distance + a3 * (distance * distance));

		float cosTheta = glm::dot(shadingNormal, normalLight);
		// The light is behind the surface: it adds nothing, so no shadow ray is needed
		if (cosTheta <= 0)
		{
			continue;
		}

		// Shadow calculation: the shadow ray goes to a random point of the light (soft shadows),
		// while the shading itself keeps using the centre of the light
		glm::vec3 shadowOrigin = point + geometricNormal * SECONDARY_RAY_COEFF;
		glm::vec3 shadowVector = sampleLightPoint(light, normalLight) - shadowOrigin;
		glm::vec3 shadowCoeff = getShadow(Ray(shadowOrigin, glm::normalize(shadowVector)),
										  glm::length(shadowVector));
		if (max(shadowCoeff.r, max(shadowCoeff.g, shadowCoeff.b)) <= 0.001f)
		{
			continue;
		}

		glm::vec3 reflection = glm::reflect(normalLight, shadingNormal);
		reflection = -reflection;

		float cosAlpha = glm::dot(view_direction, reflection);

		if (cosAlpha < 0)
		{
			cosAlpha = 0;
		}

		vec3 diffuseFromLight = diffuseColor * cosTheta;

		glm::vec3 specularColor(0.0f);

		if (cosTheta > 0.0f && cosAlpha > 0.0f)
		{
			specularColor =
				material.specular * pow(cosAlpha, shininess);
		}

		color += (diffuseFromLight + specularColor) * light->color * attenuation * shadowCoeff;
	}

	// Light given off by the surface itself
	if (material.noiseDisc)
	{
		color += material.emission * discEmission(uv.x, uv.y * (float)M_TWO_PI);
	}
	else
	{
		color += material.emission;
	}

	return color;
}

/**
 Finds the first object that a ray meets
 @return The closest hit, with hit = false if the ray leaves the scene
 */
Hit findClosestHit(const Ray &ray)
{
	Hit closest_hit;

	closest_hit.hit = false;
	closest_hit.distance = INFINITY;

	for (size_t k = 0; k < objects.size(); k++)
	{
		if (objects[k] == ray.ignoredObject)
			continue;

		Hit hit = objects[k]->intersect(ray);
		if (hit.hit == true && hit.distance < closest_hit.distance && hit.distance > 0.0001f)
			closest_hit = hit;
	}
	return closest_hit;
}

/**
 Functions that computes a color along the ray
 @param ray Ray that should be traced through the scene
 @return Color at the intersection point
 */
glm::vec3 trace_ray(Ray ray)
{
	return shade(ray, findClosestHit(ray));
}

/**
 Computes the colour seen along a ray whose closest hit is already known
 @param ray Ray that was traced through the scene
 @param closest_hit First object that the ray meets
 @return Color at the intersection point
 */
glm::vec3 shade(Ray ray, Hit closest_hit)
{
	glm::vec3 color(0.0);

	if (closest_hit.hit)
	{
		// Objects that bend light (the black hole) have no surface to shade
		if (closest_hit.object->bendRay(ray, color))
			return color;

		Material *objMaterial = &closest_hit.object->material;

		// If fully reflective no reason to calculate color normally
		if (objMaterial->reflection < 0.99f && !objMaterial->refracts)
		{
			color = PhongModel(closest_hit.intersection, closest_hit.normal, glm::normalize(-ray.direction), closest_hit.object->getMaterial(), closest_hit);
			color = color * (1.0f - objMaterial->reflection);
		}
		else
		{
			// Calculate only specular part
			Material specularMaterial = closest_hit.object->getMaterial();
			specularMaterial.diffuse = vec3(0.0f);
			specularMaterial.ambient = vec3(0.0f);
			color = PhongModel(closest_hit.intersection, closest_hit.normal, glm::normalize(-ray.direction), specularMaterial, closest_hit);
		}

		// If reflects a bit of light
		if (objMaterial->reflection > 0.001f && !objMaterial->refracts && ray.recursionDepth > 0)
		{
			vec3 reflectedRayDirection = glm::normalize(glm::reflect(ray.direction, closest_hit.normal));
			vec3 n = closest_hit.normal;
			if (glm::dot(reflectedRayDirection, n) < 0.0f)
				n = -n;

			Ray reflectedRay = Ray(closest_hit.intersection + n * SECONDARY_RAY_COEFF * 10.0f, reflectedRayDirection, ray.recursionDepth - 1);
			reflectedRay.comingFromMaterial = ray.comingFromMaterial;
			color += trace_ray(reflectedRay) * objMaterial->reflection * objMaterial->reflectionTint;
		}

		// If refracts
		if (objMaterial->refracts && ray.recursionDepth > 0)
		{
			vec3 refractNormal = closest_hit.normal;
			if (glm::dot(ray.direction, refractNormal) > 0.0f)
			{
				refractNormal = -refractNormal;
			}

			float cosTheta = glm::clamp(glm::dot(ray.direction, refractNormal), -1.0f, 1.0f);
			float enterSin = sqrt(max(0.0f, 1.0f - cosTheta * cosTheta));
			Material *targetMaterial = objMaterial == ray.comingFromMaterial ? &air : objMaterial;
			float mat1 = ray.comingFromMaterial->refractiveIndex;
			float mat2 = targetMaterial->refractiveIndex;
			float mat1ByMat2 = mat1 / mat2;

			float decidor = mat1ByMat2 * enterSin;

			vec3 reflectedRayDirection = glm::normalize(glm::reflect(ray.direction, closest_hit.normal));
			Ray reflectedRay = Ray(closest_hit.intersection + SECONDARY_RAY_COEFF * reflectedRayDirection, reflectedRayDirection, ray.recursionDepth - 1);
			reflectedRay.comingFromMaterial = ray.comingFromMaterial;
			vec3 reflactedColor = trace_ray(reflectedRay);
			;
			// Total internal relfection
			if (decidor >= 1.0f)
			{
				color += reflactedColor;
			}
			// Refract + fresnel
			else
			{
				vec3 refractiveRayDirection = glm::refract(ray.direction, refractNormal, mat1ByMat2);

				// Fresnel
				cosTheta = -cosTheta;
				float cosPhi = glm::dot(refractiveRayDirection, -1.0f * refractNormal);
				float fresnelCoeff = 0.5 * (pow((mat1 * cosTheta - mat2 * cosPhi) / (mat1 * cosTheta + mat2 * cosPhi), 2) + pow((mat1 * cosPhi - mat2 * cosTheta) / (mat1 * cosPhi + mat2 * cosTheta), 2));

				fresnelCoeff = glm::clamp(fresnelCoeff, 0.0f, 1.0f);

				Ray refractiveRay = Ray(closest_hit.intersection - SECONDARY_RAY_COEFF * refractNormal,
										refractiveRayDirection,
										ray.recursionDepth - 1);
				refractiveRay.comingFromMaterial = targetMaterial;

				color += trace_ray(refractiveRay) * (1.0f - fresnelCoeff);
				color += reflactedColor * fresnelCoeff;
			}
		}

		// Beer-Lambert absorption along the path travelled through the current medium (no-op in air)
		color *= glm::exp(-ray.comingFromMaterial->absorption * closest_hit.distance);
	}
	else
	{
		// The ray left the scene: it sees the environment
		color = sampleEnvironment(ray.direction);
	}
	return color;
}
/// Camera: where it is, the point it looks at, which way is up for it, and its horizontal field of view in degrees
glm::vec3 cameraPosition(0.0f, 0.0f, 0.0f);
glm::vec3 cameraTarget(0.0f, 0.0f, 1.0f);
glm::vec3 cameraUp(0.0f, 1.0f, 0.0f);
float cameraFov = 90.0f;

/**
 Function defining the scene: the last position of a famous chess game (the "Immortal Game", 1851),
 played with gold against glass on a marble board that floats in space next to a black hole.
 Gold gave away its queen, both rooks and a bishop to win; those pieces drift towards the hole.
 */
void sceneDefinition()
{
	// ---------- Camera ----------

	cameraPosition = glm::vec3(-4.7f, 1.65f, 7.3f);
	cameraTarget = glm::vec3(0.0f, 0.9f, 1.4f);
	cameraFov = 58.0f;

	// Axes of the camera. The things in the sky are placed by where they should appear in the picture
	glm::vec3 forward = glm::normalize(cameraTarget - cameraPosition);
	glm::vec3 right = glm::normalize(glm::cross(cameraUp, forward));
	glm::vec3 up = glm::cross(forward, right);

	// Direction that appears `degreesRight` and `degreesUp` away from the centre of the picture
	auto skyDirection = [&](float degreesRight, float degreesUp)
	{
		float a = glm::radians(degreesRight), e = glm::radians(degreesUp);
		return cos(e) * (cos(a) * forward + sin(a) * right) + sin(e) * up;
	};
	// Point at a given distance from the camera in that direction
	auto sky = [&](float degreesRight, float degreesUp, float distance)
	{
		return cameraPosition + distance * skyDirection(degreesRight, degreesUp);
	};

	// ---------- Helpers ----------

	auto turn = [](float degrees, glm::vec3 axis)
	{
		return glm::rotate(glm::mat4(1.0f), glm::radians(degrees), axis);
	};
	// Matrix that puts an object of size 1 at `position`, with the given size and rotation
	auto placed = [](glm::vec3 position, float size, glm::mat4 rotation)
	{
		return glm::translate(glm::mat4(1.0f), position) * rotation * glm::scale(glm::mat4(1.0f), glm::vec3(size));
	};

	// Loads a mesh that will be placed in the scene with MeshInstance, any number of times
	auto loadMesh = [](const std::string &path)
	{
		Mesh *mesh = new Mesh(path.c_str(), Material());
		mesh->transform(glm::mat4(1.0f)); // keeps the mesh as it is in the file; computes missing normals and builds its tree
		return mesh;
	};

	// Textured sphere; `rotation` turns the texture on it
	auto addPlanet = [&](glm::vec3 center, float radius, Material material, glm::mat4 rotation)
	{
		Sphere *planet = new Sphere(radius, center, material);
		planet->setTransformation(rotation);
		objects.push_back(planet);
	};

	// ---------- Materials ----------

	// Coloured glass: absorption is what the glass removes per unit distance (Beer-Lambert),
	// so thin parts stay pale and thick parts get dark and saturated
	auto makeGlass = [](glm::vec3 absorption, float refractiveIndex)
	{
		Material m;
		m.diffuse = glm::vec3(0.0f);
		m.specular = glm::vec3(0.8f);
		m.shininess = 150.0f;
		m.refracts = true;
		m.refractiveIndex = refractiveIndex;
		m.absorption = absorption;
		return m;
	};
	Material glass = makeGlass(glm::vec3(2.2f, 0.5f, 0.1f), 1.5f); // takes away red: blue-green
	Material ruby = makeGlass(glm::vec3(0.12f, 2.4f, 1.9f), 1.5f); // takes away green and blue: red

	// Polished gold: it reflects a golden image of its surroundings
	Material gold;
	gold.diffuse = glm::vec3(1.0f, 0.7f, 0.22f);
	gold.ambient = glm::vec3(0.5f, 0.33f, 0.1f);
	gold.specular = glm::vec3(1.0f, 0.85f, 0.5f);
	gold.shininess = 90.0f;
	gold.reflection = 0.5f;
	gold.reflectionTint = glm::vec3(1.0f, 0.8f, 0.42f);

	// Board. The light squares and the rim are marble made with Perlin noise: white stone with wide dark
	// veins and nearly black stone with thin pale veins. The noise is a function of the position in space,
	// so the veins of the rim run on around its edges, as in a block cut out of real stone.
	// The dark squares are photographed marble (ambientcg.com, CC0) with normal and roughness maps.
	Material lightSquares;
	lightSquares.diffuse = glm::vec3(0.8f, 0.78f, 0.74f);
	lightSquares.noiseMarble = true;
	lightSquares.noiseColor = glm::vec3(0.03f, 0.05f, 0.1f);
	lightSquares.noiseScale = 0.55f;
	lightSquares.noiseVeins = 0.45f;
	lightSquares.specular = glm::vec3(0.35f);
	lightSquares.shininess = 80.0f;
	lightSquares.reflection = 0.1f;

	Material darkSquares;
	darkSquares.texture = new ImageReader("./textures/space/marble009_color_2k.jpg");
	darkSquares.normalMap = new ImageReader("./textures/space/marble009_normalgl_2k.jpg");
	darkSquares.roughnessMap = new ImageReader("./textures/space/marble009_roughness_2k.jpg");
	darkSquares.diffuse = glm::vec3(2.0f); // brightens the very dark photograph, so that shadows show on it
	darkSquares.specular = glm::vec3(0.5f);
	darkSquares.reflection = 0.35f;
	darkSquares.textureScaling = glm::vec2(2.0f);

	Material boardRim;
	boardRim.diffuse = glm::vec3(0.015f, 0.03f, 0.027f);
	boardRim.noiseMarble = true;
	boardRim.noiseColor = glm::vec3(0.85f, 0.9f, 0.8f);
	boardRim.noiseScale = 0.9f;
	boardRim.noiseVeins = 0.15f;
	boardRim.specular = glm::vec3(0.3f);
	boardRim.shininess = 80.0f;
	boardRim.reflection = 0.12f;

	// Base of the board: stone tiles whose relief comes from a normal map (3dtextures.me, CC0)
	Material boardBase;
	boardBase.texture = new ImageReader("./textures/tile072/Tiles_072_basecolor.png");
	boardBase.normalMap = new ImageReader("./textures/tile072/Tiles_072_normal.png");
	boardBase.roughnessMap = new ImageReader("./textures/tile072/Tiles_072_roughness.png");
	boardBase.ambientOcclusionMap = new ImageReader("./textures/tile072/Tiles_072_ambientOcclusion.png");
	boardBase.specular = glm::vec3(0.35f);
	boardBase.textureScaling = glm::vec2(0.8f);

	// ---------- Environment ----------

	// Rays that leave the scene see the Milky Way (solarsystemscope.com, CC BY 4.0)
	environmentMap = new ImageReader("./textures/environment/8k_stars_milky_way.jpg");
	environmentIntensity = 22.0f;
	// The map has the band of the Milky Way along its equator and the bright centre of the galaxy at +z.
	// The rows of this matrix are the axes of the map in the scene: the centre of the galaxy is put
	// in the upper part of the picture and the band is tilted.
	{
		glm::vec3 galaxyCenter = skyDirection(-6.0f, 13.0f);
		glm::vec3 galaxyPole = glm::vec3(turn(-32.0f, galaxyCenter) * glm::vec4(glm::normalize(up - glm::dot(up, galaxyCenter) * galaxyCenter), 0.0f));
		environmentOrientation = glm::transpose(glm::mat3(glm::cross(galaxyPole, galaxyCenter), galaxyPole, galaxyCenter));
	}
	ambient_light = glm::vec3(0.03f);

	// ---------- Board ----------

	// One square is one unit; the top of the board is the plane y = 0 and its centre is the origin.
	// Files a..h run along +x and ranks 1..8 along +z.
	objects.push_back(new Box(boardRim, glm::translate(glm::mat4(1.0f), glm::vec3(0.0f, -0.07f, 0.0f)) *
											glm::scale(glm::mat4(1.0f), glm::vec3(4.5f, 0.06f, 4.5f))));
	objects.push_back(new Box(boardBase, glm::translate(glm::mat4(1.0f), glm::vec3(0.0f, -0.53f, 0.0f)) *
											 glm::scale(glm::mat4(1.0f), glm::vec3(4.36f, 0.4f, 4.36f))));
	objects.push_back(new CheckerSquares(0, darkSquares, glm::mat4(1.0f)));
	objects.push_back(new CheckerSquares(1, lightSquares, glm::mat4(1.0f)));

	// ---------- Chess pieces ----------

	// Two downloaded chess sets are prepared by tools/prepare_space_assets.py:
	// "chess_" is the classic one (rounded by subdivision), "chess2_" a more ornate one
	const std::string chessSet = "./meshes/space/chess_";
	Mesh *pawn = loadMesh(chessSet + "pawn.obj");
	Mesh *rook = loadMesh(chessSet + "rook.obj");
	Mesh *knight = loadMesh(chessSet + "knight.obj");
	Mesh *bishop = loadMesh(chessSet + "bishop.obj");
	Mesh *queen = loadMesh(chessSet + "queen.obj");
	Mesh *king = loadMesh(chessSet + "king.obj");

	// Puts a piece on a square given by its chess name (file 'a'..'h', rank 1..8), turned around its axis.
	// The pieces stand a hair above the board, so that a ray leaving a glass piece through its base
	// still has the board in front of it.
	auto addPiece = [&](Mesh *mesh, const Material &material, char file, int rank, float degrees)
	{
		glm::vec3 position(file - 'a' - 3.5f, 0.004f, rank - 4.5f);
		objects.push_back(new MeshInstance(mesh, material, placed(position, 1.0f, turn(degrees, glm::vec3(0, 1, 0)))));
	};

	// Gold (White): king e2, knights d5 and g7, bishop e7, pawns a2 c2 d3 e5 g4 h5
	addPiece(king, gold, 'e', 2, 0.0f);
	addPiece(knight, gold, 'd', 5, 180.0f);
	addPiece(knight, gold, 'g', 7, 180.0f);
	addPiece(bishop, gold, 'e', 7, 0.0f);
	addPiece(pawn, gold, 'a', 2, 0.0f);
	addPiece(pawn, gold, 'c', 2, 0.0f);
	addPiece(pawn, gold, 'd', 3, 0.0f);
	addPiece(pawn, gold, 'e', 5, 0.0f);
	addPiece(pawn, gold, 'g', 4, 0.0f);
	addPiece(pawn, gold, 'h', 5, 0.0f);

	// Glass (Black), checkmated: king d8, queen a1, rooks a8 h8, bishops c8 g1, knights a6 f6, pawns a7 b5 d7 f7 h7.
	// The king and the queen are of red glass, the rest of the army of blue-green glass.
	addPiece(king, ruby, 'd', 8, 0.0f);
	addPiece(queen, ruby, 'a', 1, 0.0f);
	addPiece(rook, glass, 'a', 8, 0.0f);
	addPiece(rook, glass, 'h', 8, 0.0f);
	addPiece(bishop, glass, 'c', 8, 0.0f);
	addPiece(bishop, glass, 'g', 1, 0.0f);
	addPiece(knight, glass, 'a', 6, 0.0f);
	addPiece(knight, glass, 'f', 6, 0.0f);
	addPiece(pawn, glass, 'a', 7, 0.0f);
	addPiece(pawn, glass, 'b', 5, 0.0f);
	addPiece(pawn, glass, 'd', 7, 0.0f);
	addPiece(pawn, glass, 'f', 7, 0.0f);
	addPiece(pawn, glass, 'h', 7, 0.0f);

	// ---------- Black hole ----------

	glm::vec3 holeCenter = sky(4.0f, 9.5f, 160.0f);
	float discRadius = 36.0f;		 // outer edge of the gas disc
	const float discInner = 0.3f;	 // its inner edge, as a fraction of the outer one
	float schwarzschildRadius = discRadius * discInner / 3.0f; // the gas starts at 3 Schwarzschild radii

	// Rotation for a disc, a ring or a planet at `position`: it turns the y axis into the axis of the
	// object. Seen from the camera, the axis leans `tilt` degrees towards the viewer (0 would show a
	// disc exactly edge-on, 90 face-on) and `roll` degrees sideways.
	auto tiltedFrame = [&](glm::vec3 position, float tilt, float roll)
	{
		glm::vec3 view = glm::normalize(position - cameraPosition);
		glm::vec3 side = glm::normalize(glm::cross(up, view));
		glm::vec3 above = glm::cross(view, side);
		glm::vec3 axis = glm::vec3(turn(roll, view) * glm::vec4(cos(glm::radians(tilt)) * above - sin(glm::radians(tilt)) * view, 0.0f));
		glm::vec3 x = glm::normalize(glm::cross(axis, view));
		glm::vec3 z = glm::cross(x, axis);
		return glm::mat4(glm::vec4(x, 0.0f), glm::vec4(axis, 0.0f), glm::vec4(z, 0.0f), glm::vec4(0.0f, 0.0f, 0.0f, 1.0f));
	};

	// Glowing gas: its look comes from Perlin noise (discOpacity and discEmission)
	Material gas;
	gas.diffuse = glm::vec3(0.0f);
	gas.noiseDisc = true;
	gas.emission = glm::vec3(2.6f);
	gas.castsShadow = false;
	objects.push_back(new Ring(discInner, gas, placed(holeCenter, discRadius, tiltedFrame(holeCenter, 8.0f, -14.0f))));
	objects.push_back(new GravityLens(holeCenter, schwarzschildRadius, 1.7f * discRadius));

	// ---------- Planets ----------

	Material earthSurface;
	earthSurface.texture = new ImageReader("./textures/space/earth_clouds.jpg");
	earthSurface.diffuse = glm::vec3(0.75f);
	earthSurface.castsShadow = false; // the light that the Earth sends to the scene starts at its centre (see Lights)
	glm::vec3 earthCenter = sky(21.5f, -4.0f, 120.0f);
	addPlanet(earthCenter, 25.0f, earthSurface, tiltedFrame(earthCenter, 20.0f, 23.0f) * turn(200.0f, glm::vec3(0, 1, 0)));

	Material moonSurface;
	moonSurface.texture = new ImageReader("./textures/other/2k_moon.jpg");
	addPlanet(sky(13.0f, 17.5f, 180.0f), 5.5f, moonSurface, turn(60.0f, glm::vec3(0, 1, 0)));

	// Saturn; the rings are partly transparent (stochastic transparency from their opacity map)
	glm::vec3 saturnCenter = sky(-20.0f, 12.0f, 230.0f);
	float saturnRadius = 15.0f;
	glm::mat4 saturnFrame = tiltedFrame(saturnCenter, 20.0f, 24.0f);
	Material saturnSurface;
	saturnSurface.texture = new ImageReader("./textures/other/2k_saturn.jpg");
	addPlanet(saturnCenter, saturnRadius, saturnSurface, saturnFrame);

	Material saturnRings;
	saturnRings.texture = new ImageReader("./textures/space/saturn_ring_color.png");
	saturnRings.opacityMap = new ImageReader("./textures/space/saturn_ring_alpha.png");
	objects.push_back(new Ring(1.24f / 2.27f, saturnRings, placed(saturnCenter, 2.27f * saturnRadius, saturnFrame)));

	// Jupiter is behind the camera: it is only seen as a reflection, in the gold and in the visor of the astronaut
	Material jupiterSurface;
	jupiterSurface.texture = new ImageReader("./textures/other/2k_jupiter.jpg");
	glm::vec3 jupiterCenter = cameraPosition - 230.0f * glm::normalize(forward + 0.25f * up - 0.15f * right);
	addPlanet(jupiterCenter, 85.0f, jupiterSurface, turn(15.0f, forward));

	// ---------- Asteroids ----------

	// One rock mesh (polyhaven.com, CC0), placed many times with different sizes and rotations.
	// Its surface detail comes from a normal map.
	Mesh *rock = loadMesh("./meshes/space/moon_rock_01.obj");
	Material rockSurface;
	rockSurface.texture = new ImageReader("./textures/space/moon_rock_01_diff_2k.jpg");
	rockSurface.normalMap = new ImageReader("./textures/space/moon_rock_01_nor_gl_2k.jpg");
	rockSurface.roughnessMap = new ImageReader("./textures/space/moon_rock_01_rough_2k.jpg");
	rockSurface.ambientOcclusionMap = new ImageReader("./textures/space/moon_rock_01_ao_2k.jpg");
	rockSurface.specular = glm::vec3(0.15f);

	std::mt19937 scatter(11);
	auto randomBetween = [&](float low, float high)
	{
		return low + (high - low) * (scatter() >> 8) * (1.0f / 16777216.0f);
	};
	auto randomRotation = [&]()
	{
		return turn(randomBetween(0.0f, 360.0f), glm::vec3(0, 1, 0)) *
			   turn(randomBetween(0.0f, 360.0f), glm::vec3(1, 0, 0)) *
			   turn(randomBetween(0.0f, 360.0f), glm::vec3(0, 0, 1));
	};

	// {degrees right, degrees up, distance, size}
	const float rocks[][4] = {
		{-12.5f, 18.0f, 60.0f, 3.6f},
		{7.5f, 19.0f, 75.0f, 3.2f},
		{-1.5f, 5.5f, 85.0f, 2.6f},
		{-25.0f, 19.5f, 24.0f, 1.5f},
		{9.0f, 13.0f, 26.0f, 0.8f},
	};
	for (const float *r : rocks)
	{
		objects.push_back(new MeshInstance(rock, rockSurface, placed(sky(r[0], r[1], r[2]), r[3], randomRotation())));
	}

	// ---------- The pieces that Gold gave away, and the three pawns it took ----------

	// They drift away from the board along a curve that ends in the black hole, tumbling as they go.
	// {mesh, gold or glass, degrees right and up in the picture, distance from the camera,
	//  degrees it has turned over sideways, degrees it leans towards the camera}
	struct Drifting
	{
		Mesh *mesh;
		bool isGold;
		float degreesRight, degreesUp, distance, roll, lean;
	};
	const Drifting drifting[] = {
		{queen, true, -16.0f, 6.5f, 9.0f, 110.0f, 20.0f},
		{pawn, false, -12.5f, 10.5f, 12.0f, -60.0f, -25.0f},
		{rook, true, -9.0f, 12.8f, 16.0f, 140.0f, 30.0f},
		{pawn, true, -6.0f, 14.2f, 21.0f, 40.0f, -30.0f},
		{bishop, true, -3.2f, 14.6f, 28.0f, -110.0f, 15.0f},
		{pawn, false, -0.8f, 14.4f, 38.0f, 75.0f, 40.0f},
		{rook, true, 1.2f, 13.4f, 52.0f, -35.0f, -20.0f},
		{pawn, false, 2.9f, 11.9f, 80.0f, -80.0f, -35.0f},
	};
	for (const Drifting &d : drifting)
	{
		objects.push_back(new MeshInstance(d.mesh, d.isGold ? gold : glass,
										   placed(sky(d.degreesRight, d.degreesUp, d.distance), 1.0f,
												  turn(d.roll, forward) * turn(d.lean, right))));
	}

	// The second pawn that Gold lost has only just left the board: it floats past its near edge,
	// turning around its middle
	objects.push_back(new MeshInstance(pawn, gold, placed(sky(-23.0f, -17.5f, 4.8f), 1.0f, turn(75.0f, forward) * turn(15.0f, right)) *
													   glm::translate(glm::mat4(1.0f), glm::vec3(0.0f, -0.45f, 0.0f))));

	// ---------- Astronaut ----------

	// The model stands on y = 0, is one unit tall and faces +z. It is first moved down by half a unit,
	// so that it turns around its middle. The camera of this renderer shows the scene mirrored
	// (its "right" is cross(up, forward)), so the model is mirrored as well: that way the flag and the
	// letters on the suit read the right way round in the picture.
	Material suit;
	suit.texture = new ImageReader("./textures/space/astronaut_basecolor_2k.jpg");
	suit.diffuse = glm::vec3(0.9f);
	suit.specular = glm::vec3(0.1f);
	suit.shininess = 20.0f;
	Mesh *astronaut = loadMesh("./meshes/astronaut2/astronaut_3d_model.obj");
	glm::mat4 astronautModel = glm::scale(glm::mat4(1.0f), glm::vec3(-1.0f, 1.0f, 1.0f)) * glm::translate(glm::mat4(1.0f), glm::vec3(0.0f, -0.5f, 0.0f));
	// Turned towards the camera and the board, leaning forward and tipped to one side, as if drifting
	glm::mat4 astronautPose = turn(5.0f, glm::vec3(0, 1, 0)) * turn(-20.0f, glm::vec3(0, 0, 1)) * turn(15.0f, glm::vec3(1, 0, 0));
	glm::mat4 astronautMatrix = placed(sky(16.0f, 6.0f, 7.0f), 1.5f, astronautPose) * astronautModel;
	objects.push_back(new MeshInstance(astronaut, suit, astronautMatrix));

	// The visor of the helmet is only painted on the model. Its triangles were copied into a mesh of
	// their own (tools/prepare_space_assets.py), which lies just in front of the painted one and is a
	// gold-coated mirror: it shows the board and what is behind the camera.
	Material visor;
	visor.diffuse = glm::vec3(0.3f, 0.2f, 0.05f);
	visor.specular = glm::vec3(1.0f, 0.85f, 0.5f);
	visor.shininess = 300.0f;
	visor.reflection = 0.9f;
	visor.reflectionTint = glm::vec3(1.0f, 0.8f, 0.42f);
	objects.push_back(new MeshInstance(loadMesh("./meshes/space/astronaut_visor.obj"), visor, astronautMatrix));

	// ---------- Space telescope (NASA 3D Resources) ----------

	// The model was split into one mesh per texture; the parts share one transformation
	glm::mat4 hubbleMatrix = placed(sky(22.5f, 15.5f, 30.0f), 4.0f, turn(40.0f, glm::vec3(0, 1, 0)) * turn(35.0f, glm::vec3(1, 0, 0)));
	for (int part = 1; part <= 5; part++)
	{
		std::string name = "hubble_" + std::to_string(part);
		Material material;
		material.texture = new ImageReader(("./textures/space/" + name + ".png").c_str());
		material.diffuse = glm::vec3(0.9f);
		material.specular = glm::vec3(0.5f);
		material.shininess = 40.0f;
		material.reflection = 0.15f;
		objects.push_back(new MeshInstance(loadMesh("./meshes/space/" + name + ".obj"), material, hubbleMatrix));
	}

	// ---------- Lights ----------

	// Three lights from three sides, each with its own colour: the white Sun from the left, the orange
	// gas of the black hole from behind the board and the blue Earth from the right. All are far away,
	// so their light does not get weaker across the scene (falloff 0), and all are large, which gives
	// their shadows soft edges.
	// How dark a shadow looks depends on how much stronger the main light is than everything else that
	// reaches the shadow. So the Sun is by far the strongest light, the other two and the ambient light
	// are weak, and the Sun stands low, which makes the shadows long.

	// The Sun
	glm::vec3 toSun = glm::normalize(0.35f * forward - 0.85f * right + glm::vec3(0.0f, 0.42f, 0.0f));
	Light *sun = new Light(cameraTarget + 600.0f * toSun, glm::vec3(2.0f, 1.94f, 1.8f), 12.0f);
	sun->falloff = 0.0f;
	lights.push_back(sun);

	// The Sun itself: a glowing sphere around the light. It is outside the picture, so it only shows
	// up in reflections. It must not block the light that comes from inside it.
	Material sunSurface;
	sunSurface.diffuse = glm::vec3(0.0f);
	sunSurface.emission = glm::vec3(30.0f, 27.0f, 22.0f);
	sunSurface.castsShadow = false;
	objects.push_back(new Sphere(sun->radius, sun->position, sunSurface));

	// The glowing gas around the black hole. It is low behind the board: it lights the edges of the
	// pieces that face it and throws their long shadows towards the camera.
	Light *gasLight = new Light(holeCenter, glm::vec3(1.4f, 0.7f, 0.26f), 0.6f * discRadius);
	gasLight->falloff = 0.0f;
	lights.push_back(gasLight);

	// Sunlight that the Earth throws back: a blue light as large as the planet
	Light *earthLight = new Light(earthCenter, glm::vec3(0.3f, 0.45f, 0.8f), 25.0f);
	earthLight->falloff = 0.0f;
	lights.push_back(earthLight);
}

/// The glow is made from light brighter than GLOW_THRESHOLD times white (more than a sunlit white surface
/// gives: only light sources and their mirror images), and one sample adds at most GLOW_LIMIT to it
const float GLOW_THRESHOLD = 2.0f;
const float GLOW_LIMIT = 6.0f;

/**
 Glow around the very bright parts of the picture (glowing gas, the reflection of the Sun in gold or glass).
 `glow` holds for every pixel the light that was too bright to be displayed. It is spread over the
 neighbouring pixels with a narrow and a wide Gaussian blur and added to the picture.
 */
void addGlow(vector<glm::vec3> &picture, const vector<glm::vec3> &glow, int width, int height)
{
	// The blurred glow is smooth, so it is computed at a quarter of the resolution
	const int factor = 4;
	int w = (width + factor - 1) / factor;
	int h = (height + factor - 1) / factor;

	vector<glm::vec3> small(w * h, glm::vec3(0.0f));
	for (int j = 0; j < height; j++)
		for (int i = 0; i < width; i++)
			small[(j / factor) * w + i / factor] += glow[j * width + i] / (float)(factor * factor);

	// Gaussian blur done in two passes (along x, then along y), which gives the same result as the 2D filter
	auto blur = [&](const vector<glm::vec3> &source, float sigma)
	{
		int radius = max(1, (int)ceil(3.0f * sigma));
		vector<float> weights(2 * radius + 1);
		float sum = 0.0f;
		for (int k = -radius; k <= radius; k++)
			sum += weights[k + radius] = exp(-0.5f * k * k / (sigma * sigma));
		for (float &weight : weights)
			weight /= sum;

		vector<glm::vec3> pass(w * h), result(w * h);
		for (int j = 0; j < h; j++)
			for (int i = 0; i < w; i++)
			{
				glm::vec3 value(0.0f);
				for (int k = max(-radius, -i); k <= min(radius, w - 1 - i); k++)
					value += weights[k + radius] * source[j * w + i + k];
				pass[j * w + i] = value;
			}
		for (int j = 0; j < h; j++)
			for (int i = 0; i < w; i++)
			{
				glm::vec3 value(0.0f);
				for (int k = max(-radius, -j); k <= min(radius, h - 1 - j); k++)
					value += weights[k + radius] * pass[(j + k) * w + i];
				result[j * w + i] = value;
			}
		return result;
	};

	// The sizes follow the width of the picture, so a small preview looks like the full render
	vector<glm::vec3> narrow = blur(small, 0.0025f * width / factor);
	vector<glm::vec3> wide = blur(small, 0.016f * width / factor);

	// Back to full resolution with bilinear interpolation
	for (int j = 0; j < height; j++)
		for (int i = 0; i < width; i++)
		{
			float x = glm::clamp((i + 0.5f) / factor - 0.5f, 0.0f, w - 1.0f);
			float y = glm::clamp((j + 0.5f) / factor - 0.5f, 0.0f, h - 1.0f);
			int i0 = (int)x, j0 = (int)y;
			int i1 = min(i0 + 1, w - 1), j1 = min(j0 + 1, h - 1);
			float fx = x - i0, fy = y - j0;

			auto at = [&](int a, int b)
			{
				return 0.55f * narrow[b * w + a] + 0.45f * wide[b * w + a];
			};
			picture[j * width + i] += glm::mix(glm::mix(at(i0, j0), at(i1, j0), fx), glm::mix(at(i0, j1), at(i1, j1), fx), fy);
		}
}

/**
 Usage: main [output file [width height [samples per axis]]]
 Without arguments the full picture is written to ./result.ppm. A small size with 1 sample per axis
 gives a preview in a few seconds, e.g.  main preview.ppm 771 540 1
 */
int main(int argc, const char *argv[])
{

	auto startTime = std::chrono::steady_clock::now(); // variable for keeping the time of the rendering

	int width = 3084;  // width of the image
	int height = 2160; // height of the image

	if (argc >= 4)
	{
		width = max(1, atoi(argv[2]));
		height = max(1, atoi(argv[3]));
	}
	if (argc >= 5)
	{
		SAMPLES_PER_AXIS = max(1, atoi(argv[4]));
	}

	sceneDefinition(); // Let's define a scene

	// Axes of the camera: it looks along `forward`, x of the picture goes along `right` and y along `up`
	glm::vec3 forward = glm::normalize(cameraTarget - cameraPosition);
	glm::vec3 right = glm::normalize(glm::cross(cameraUp, forward));
	glm::vec3 up = glm::cross(forward, right);

	// The picture plane is at distance 1 in front of the camera
	float halfWidthInCoor = tan(cameraFov / 2 * M_PI / 180); // IN Coordinates
	float pixel_width = halfWidthInCoor * 2 / width;

	float leftEdge = -pixel_width * width / 2;
	float topEdge = pixel_width * height / 2;

	// The picture before tone mapping, and the light of every pixel that is too bright to display
	vector<glm::vec3> picture(width * height);
	vector<glm::vec3> glow(width * height);

	// Render on all CPU cores: every thread keeps taking the next column that is not rendered yet.
	// Pixels are independent and the scene is only read, so no locking is needed.
	const int sampleCount = SAMPLES_PER_AXIS * SAMPLES_PER_AXIS;
	std::atomic<int> nextColumn(0);
	auto renderColumns = [&]()
	{
		// Which cell of the lights each sample of the pixel uses; reshuffled for every pixel
		vector<int> lightCells(sampleCount);
		std::iota(lightCells.begin(), lightCells.end(), 0);

		int i;
		while ((i = nextColumn++) < width)
			for (int j = 0; j < height; j++)
			{
				if (sampleCount > 1)
					std::shuffle(lightCells.begin(), lightCells.end(), randomGenerator);

				glm::vec3 color(0.0f);
				glm::vec3 excess(0.0f);
				for (int sample = 0; sample < sampleCount; sample++)
				{
					// Position of the sample inside the pixel, in [0, 1): a random point of its
					// grid cell, or the pixel centre when there is a single sample
					float offsetX = 0.5f;
					float offsetY = 0.5f;
					if (sampleCount > 1)
					{
						offsetX = (sample % SAMPLES_PER_AXIS + randomFloat()) / SAMPLES_PER_AXIS;
						offsetY = (sample / SAMPLES_PER_AXIS + randomFloat()) / SAMPLES_PER_AXIS;
					}
					lightSampleCell = lightCells[sample];

					// Definition of the ray
					float pointX = leftEdge + (i + offsetX) * pixel_width;
					float pointY = topEdge - (j + offsetY) * pixel_width;

					glm::vec3 direction = glm::normalize(forward + pointX * right + pointY * up);
					Ray ray(cameraPosition, direction); // ray traversal

					// Each sample is limited to what the image can display before averaging,
					// otherwise one very bright sample would wipe out the anti-aliasing of an edge.
					// Light that is much brighter than that is kept separately and becomes the glow around bright things.
					glm::vec3 sampleColor = trace_ray(ray);
					color += glm::min(sampleColor, glm::vec3(1.0f));
					excess += glm::clamp(sampleColor - GLOW_THRESHOLD, glm::vec3(0.0f), glm::vec3(GLOW_LIMIT));
				}

				picture[j * width + i] = color / (float)sampleCount;
				glow[j * width + i] = excess / (float)sampleCount;
			}
	};

	unsigned int threadCount = max(1u, std::thread::hardware_concurrency());
	vector<std::thread> threads;
	for (unsigned int k = 0; k < threadCount; k++)
		threads.emplace_back(renderColumns);
	for (std::thread &thread : threads)
		thread.join();

	addGlow(picture, glow, width, height);

	Image image(width, height); // Create an image where we will store the result
	for (int j = 0; j < height; j++)
		for (int i = 0; i < width; i++)
			image.setPixel(i, j, toneMapping(picture[j * width + i]));

	float seconds = std::chrono::duration<float>(std::chrono::steady_clock::now() - startTime).count();
	cout << "It took " << seconds << " seconds to load the scene and render the image on " << threadCount << " threads." << endl;
	cout << "I could render at " << 1.0f / seconds << " frames per second." << endl;

	// Writing the final results of the rendering
	if (argc >= 2)
	{
		image.writeImage(argv[1]);
	}
	else
	{
		image.writeImage("./result.ppm");
	}

	return 0;
}
