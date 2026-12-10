/**
@file main.cpp
*/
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

class Object;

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
const int SAMPLES_PER_AXIS = 3;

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

/**
 * Looks up the environment map in a given direction, with bilinear filtering
 * @param direction Direction of the ray leaving the scene
 * @return Linear colour of the environment, black if there is no environment map
 */
glm::vec3 sampleEnvironment(glm::vec3 direction)
{
	if (environmentMap == nullptr)
		return glm::vec3(0.0f);

	direction = glm::normalize(direction);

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
	t = pow(t, 0.35f);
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
		Hit hit = objects[i]->intersect(ray);
		if (hit.hit == true && hit.distance > 0.0001f && hit.distance < distance) // avoid same object intersection
		{
			if (!hit.object->getMaterial().refracts)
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
			coeff *= glm::exp(-hit.object->getMaterial().absorption * insideDistance);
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
		material.roughnessMap != nullptr)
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

	for (Light *light : lights)
	{

		glm::vec3 lightPointVector = light->position - point;
		glm::vec3 normalLight = glm::normalize(lightPointVector);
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

		float cosTheta = glm::dot(shadingNormal, normalLight);
		if (cosTheta < 0)
		{
			cosTheta = 0;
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

		float distance = glm::distance(light->position, point);

		float a1 = 1.0f;
		float a2 = 0.08f;
		float a3 = 0.03f;

		float attenuation = 1.0f / (a1 + a2 * distance + a3 * (distance * distance));

		color += (diffuseFromLight + specularColor) * light->color * attenuation * shadowCoeff;
	}

	return color;
}

/**
 Functions that computes a color along the ray
 @param ray Ray that should be traced through the scene
 @return Color at the intersection point
 */
glm::vec3 trace_ray(Ray ray)
{

	Hit closest_hit;

	closest_hit.hit = false;
	closest_hit.distance = INFINITY;

	for (int k = 0; k < objects.size(); k++)
	{
		Hit hit = objects[k]->intersect(ray);
		if (hit.hit == true && hit.distance < closest_hit.distance && hit.distance > 0.0001f)
			closest_hit = hit;
	}

	glm::vec3 color(0.0);

	if (closest_hit.hit)
	{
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
			color += trace_ray(reflectedRay) * objMaterial->reflection;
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
/**
 Function defining the scene
 */
void sceneDefinition(glm::vec3 camera_origin)
{
	const float floorY = -3.0f;

	// ---------- Materials ----------

	// Oak floor: textured, normal-mapped and slightly reflective
	Material oakFloor;
	oakFloor.texture = new ImageReader("./textures/oak_wood/textures/oak_wood_planks_diff_2k.jpg");
	oakFloor.normalMap = new ImageReader("./textures/oak_wood/textures/oak_wood_planks_nor_gl_2k.jpg");
	oakFloor.roughnessMap = new ImageReader("./textures/oak_wood/textures/oak_wood_planks_rough_2k.jpg");
	oakFloor.ambientOcclusionMap = new ImageReader("./textures/oak_wood/textures/oak_wood_planks_ao_2k.jpg");
	oakFloor.ambient = vec3(0.05f);
	oakFloor.specular = vec3(0.2f);
	oakFloor.shininess = 40.0f;
	oakFloor.reflection = 0.12f;
	oakFloor.textureScaling = glm::vec2(0.2f);

	Material marble;
	marble.texture = new ImageReader("./textures/marble/textures/marble_tiles_diff_2k.jpg");
	marble.normalMap = new ImageReader("./textures/marble/textures/marble_tiles_nor_gl_2k.jpg");
	marble.roughnessMap = new ImageReader("./textures/marble/textures/marble_tiles_rough_2k.jpg");
	marble.ambient = vec3(0.05f);
	marble.specular = vec3(0.4f);
	marble.shininess = 60.0f;
	marble.textureScaling = glm::vec2(3.0f, 2.0f);

	Material earthTexture;
	earthTexture.texture = new ImageReader("./textures/other/earth.jpg");
	earthTexture.ambient = vec3(0.05f);
	earthTexture.specular = vec3(0.3f);
	earthTexture.shininess = 30.0f;

	Material pebbles;
	pebbles.texture = new ImageReader("./textures/other/pebbelsDiffuse.jpg");
	pebbles.normalMap = new ImageReader("./textures/other/pebbelsNormals.jpg");
	pebbles.ambient = vec3(0.05f);
	pebbles.specular = vec3(0.2f);
	pebbles.shininess = 20.0f;
	pebbles.textureScaling = glm::vec2(2.0f);

	Material spotTexture;
	spotTexture.texture = new ImageReader("./textures/other/spot_texture.png");
	spotTexture.ambient = vec3(0.05f);
	spotTexture.specular = vec3(0.15f);
	spotTexture.shininess = 20.0f;

	Material mirror;
	mirror.diffuse = glm::vec3(0.0f);
	mirror.specular = glm::vec3(1.0f);
	mirror.shininess = 100.0f;
	mirror.reflection = 1.0f;

	// Polished metal for the dragon: mostly reflection, with a warm tint from the diffuse part
	Material bronze;
	bronze.diffuse = glm::vec3(0.75f, 0.45f, 0.15f);
	bronze.ambient = glm::vec3(0.08f, 0.05f, 0.02f);
	bronze.specular = glm::vec3(1.0f, 0.8f, 0.5f);
	bronze.shininess = 80.0f;
	bronze.reflection = 0.55f;

	// Glazed ceramic for the teapot
	Material ceramic;
	ceramic.diffuse = glm::vec3(0.7f, 0.08f, 0.08f);
	ceramic.ambient = glm::vec3(0.07f, 0.01f, 0.01f);
	ceramic.specular = glm::vec3(0.9f);
	ceramic.shininess = 120.0f;
	ceramic.reflection = 0.15f;
	// Perlin noise bumps: an uneven, hand-made glaze
	ceramic.noiseBump = 0.25f;
	ceramic.noiseScale = 7.0f;

	// Perlin noise marble for the statue: white stone with dark veins
	Material veinedMarble;
	veinedMarble.diffuse = glm::vec3(0.9f, 0.88f, 0.84f);
	veinedMarble.specular = glm::vec3(0.4f);
	veinedMarble.shininess = 60.0f;
	veinedMarble.noiseMarble = true;
	veinedMarble.noiseColor = glm::vec3(0.12f, 0.16f, 0.22f);
	veinedMarble.noiseScale = 0.9f;

	// Helper for coloured glass: absorption is what the glass removes per unit distance
	auto makeGlass = [](glm::vec3 absorption, float refractiveIndex)
	{
		Material m;
		m.diffuse = glm::vec3(0.0f);
		m.specular = glm::vec3(0.6f);
		m.shininess = 120.0f;
		m.refracts = true;
		m.refractiveIndex = refractiveIndex;
		m.absorption = absorption;
		return m;
	};
	Material greenGlass = makeGlass(glm::vec3(0.5f, 0.08f, 0.4f), 1.5f);
	Material blueGlass = makeGlass(glm::vec3(0.9f, 0.35f, 0.05f), 1.5f);

	// ---------- Helpers ----------

	// Upright cone with its apex at `apex` and its base on the floor
	auto addCone = [&](glm::vec3 apex, float baseRadius, Material material)
	{
		Cone *cone = new Cone(material);
		cone->setTransformation(
			glm::translate(glm::mat4(1.0f), apex) *
			glm::scale(glm::mat4(1.0f), glm::vec3(baseRadius, apex.y - floorY, baseRadius)) *
			glm::rotate(glm::mat4(1.0f), (float)M_PI, glm::vec3(1, 0, 0)));
		objects.push_back(cone);
	};

	// Loads a mesh, turns it with `orientation`, scales it to `height` and stands it on the floor at (x, z).
	// The files come in arbitrary units and positions, so the bounding box is used to fit them.
	auto addMesh = [&](const char *path, Material material, float height, float x, float z, glm::mat4 orientation)
	{
		Mesh *mesh = new Mesh(path, material);
		glm::vec3 box_min, box_max;
		mesh->getBounds(orientation, box_min, box_max);
		float scale = height / (box_max.y - box_min.y);
		glm::vec3 center = 0.5f * (box_min + box_max);
		mesh->transform(
			glm::translate(glm::mat4(1.0f), glm::vec3(x, floorY, z)) *
			glm::scale(glm::mat4(1.0f), glm::vec3(scale)) *
			glm::translate(glm::mat4(1.0f), glm::vec3(-center.x, -box_min.y, -center.z)) *
			orientation);
		objects.push_back(mesh);
	};
	auto turnY = [](float degrees)
	{
		return glm::rotate(glm::mat4(1.0f), glm::radians(degrees), glm::vec3(0, 1, 0));
	};

	// ---------- Environment and floor ----------

	// Rays that leave the scene see this image (CC0, polyhaven.com)
	environmentMap = new ImageReader("./textures/environment/cowboy_town_saloon_2k.hdr");

	objects.push_back(new Plane(glm::vec3(0, 1, 0), glm::vec3(0, floorY, 0), oakFloor));

	// ---------- Objects ----------

	// Centrepiece: polished bronze dragon, shows the environment in its reflections
	addMesh("./meshes/xyzrgb_dragon.obj", bronze, 6.5f, 0.5f, 15.0f, turnY(0.0f));

	// Coloured glass with varying thickness: thin ears are pale, the body is dark
	addMesh("./meshes/stanford-bunny.obj", greenGlass, 3.6f, -5.0f, 8.5f, turnY(180.0f));

	// Glazed teapot
	addMesh("./meshes/teapot.obj", ceramic, 2.4f, 5.0f, 8.5f, turnY(0.0f));

	// Textured mesh: the cow uses the texture coordinates stored in its file
	addMesh("./meshes/spot.obj", spotTexture, 2.2f, -2.8f, 10.5f, turnY(120.0f));

	// Marble statue at the back (Perlin noise)
	// (the file has z as its up axis, so it is first turned upright)
	addMesh("./meshes/lucy.obj", veinedMarble, 10.0f, -9.5f, 22.0f,
			turnY(0.0f) * glm::rotate(glm::mat4(1.0f), glm::radians(-90.0f), glm::vec3(1, 0, 0)));

	// Absorbing medium: four spheres of exactly the same blue glass, only the size changes.
	// The longer the path through the glass, the more light is absorbed (Beer-Lambert),
	// so the spheres and their shadows get darker and more saturated from left to right.
	float rowRadii[] = {0.35f, 0.6f, 0.85f, 1.1f};
	float rowX[] = {-2.7f, -1.6f, -0.1f, 1.9f};
	for (int k = 0; k < 4; k++)
	{
		objects.push_back(new Sphere(rowRadii[k], glm::vec3(rowX[k], floorY + rowRadii[k], 6.5f), blueGlass));
	}

	// Mirror sphere
	objects.push_back(new Sphere(2.2f, glm::vec3(8.5f, floorY + 2.2f, 15.0f), mirror));

	// Normal-mapped pebble sphere on a marble pedestal
	addCone(glm::vec3(-13.0f, 1.0f, 18.0f), 1.5f, marble);
	objects.push_back(new Sphere(1.1f, glm::vec3(-13.0f, 2.1f, 18.0f), pebbles));

	// Earth balanced on a normal-mapped marble cone
	addCone(glm::vec3(11.5f, 3.0f, 24.0f), 2.2f, marble);
	Sphere *earth = new Sphere(2.25f, glm::vec3(11.5f, 5.25f, 24.0f), earthTexture);
	earth->setTransformation(
		glm::rotate(
			glm::mat4(1.0f),
			glm::radians(260.0f),
			glm::vec3(0.2, 0.8, 0)));
	objects.push_back(earth);

	// ---------- Lights ----------
	// The last parameter is the size of the light: bigger lights give softer shadows
	lights.push_back(new Light(glm::vec3(-6, 14, 2), glm::vec3(6.0f), 1.2f));
	lights.push_back(new Light(glm::vec3(9, 8, 5), glm::vec3(3.0f), 0.8f));
	lights.push_back(new Light(glm::vec3(0, 12, 26), glm::vec3(3.0f), 1.0f));
}

int main(int argc, const char *argv[])
{

	auto startTime = std::chrono::steady_clock::now(); // variable for keeping the time of the rendering

	int width = 3084;  // width of the image
	int height = 2160; // height of the image
	float fov = 90;	   // field of view

	float distanceFromCamera = 1;
	glm::vec3 camera_origin(0, 0, 0);
	glm::vec3 viewport_center(camera_origin.x, camera_origin.y, camera_origin.z + distanceFromCamera);

	sceneDefinition(camera_origin); // Let's define a scene

	float halfWidthInCoor = tan(fov / 2 * M_PI / 180) / distanceFromCamera; // IN Coordinates
	float pixel_width = halfWidthInCoor * 2 / width;

	float leftEdge = viewport_center.x - pixel_width * width / 2;
	float topEdge = viewport_center.y + pixel_width * height / 2;

	Image image(width, height); // Create an image where we will store the result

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

					glm::vec3 pixel_point(pointX, pointY, viewport_center.z);

					glm::vec3 direction = pixel_point - camera_origin;
					direction = glm::normalize(direction);
					Ray ray(camera_origin, direction); // ray traversal

					// Each sample is limited to what the image can display before averaging,
					// otherwise one very bright sample would wipe out the anti-aliasing of an edge
					color += glm::min(trace_ray(ray), glm::vec3(1.0f));
				}

				image.setPixel(i, j, toneMapping(color / (float)sampleCount));
			}
	};

	unsigned int threadCount = max(1u, std::thread::hardware_concurrency());
	vector<std::thread> threads;
	for (unsigned int k = 0; k < threadCount; k++)
		threads.emplace_back(renderColumns);
	for (std::thread &thread : threads)
		thread.join();

	float seconds = std::chrono::duration<float>(std::chrono::steady_clock::now() - startTime).count();
	cout << "It took " << seconds << " seconds to load the scene and render the image on " << threadCount << " threads." << endl;
	cout << "I could render at " << 1.0f / seconds << " frames per second." << endl;

	// Writing the final results of the rendering
	if (argc == 2)
	{
		image.writeImage(argv[1]);
	}
	else
	{
		image.writeImage("./result.ppm");
	}

	return 0;
}
