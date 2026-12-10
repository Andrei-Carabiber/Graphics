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
	AABB_Tree *tree;
	void readMesh(const char *path)
	{
		std::ifstream file(path);
		if (!file.is_open())
		{
			std::cerr << "Failed to open OBJ file: " << path << '\n';
			return;
		}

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
			else if (prefix == "f")
			{
				glm::ivec3 f;
				glm::ivec3 fn(-1);
				std::string tokens[3];

				if (ss >> tokens[0] >> tokens[1] >> tokens[2])
				{
					for (int i = 0; i < 3; i++)
					{
						size_t firstSlash = tokens[i].find('/');

						if (firstSlash == std::string::npos)
						{
							f[i] = std::stoi(tokens[i]) - 1;
						}
						else
						{
							f[i] = std::stoi(tokens[i].substr(0, firstSlash)) - 1;

							size_t secondSlash = tokens[i].find('/', firstSlash + 1);
							if (secondSlash != std::string::npos && secondSlash + 1 < tokens[i].length())
							{
								fn[i] = std::stoi(tokens[i].substr(secondSlash + 1)) - 1;
							}
						}
					}

					this->faces.push_back(f);
					if (fn.x != -1)
					{
						this->faces_n.push_back(fn);
					}
				}
			}
		}

		std::cout << "Loaded " << path << ": "
				  << vertices.size() << " vertices, "
				  << normals.size() << " normals, "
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

	Hit intersect(Ray ray, AABB_Tree *node)
	{
		Hit closest_hit;
		Hit hit;
		hit.hit = false;
		closest_hit.hit = false;
		closest_hit.distance = INFINITY;
		bool hasNormals = !faces_n.empty();

		if (node == NULL || !node->box->intersect(ray).hit)
		{
			return closest_hit;
		}

		if (node->left == NULL && node->right == NULL)
		{
			for (size_t i = 0; i < node->faces.size(); i++)
			{
				int f_idx = node->faces[i];
				if (hasNormals)
				{
					Triangle triangle(vertices[faces[f_idx].x], vertices[faces[f_idx].y], vertices[faces[f_idx].z],
									  normals[faces_n[f_idx].x], normals[faces_n[f_idx].y], normals[faces_n[f_idx].z], this->material);
					hit = triangle.intersect(ray);
				}
				else
				{
					Triangle triangle(vertices[faces[f_idx].x], vertices[faces[f_idx].y], vertices[faces[f_idx].z], this->material);
					hit = triangle.intersect(ray);
				}

				if (hit.hit && hit.distance < closest_hit.distance)
				{
					closest_hit = hit;
					closest_hit.object = this;
				}
			}
			return closest_hit;
		}
		else
		{
			Hit left_hit = intersect(ray, node->left);
			Hit right_hit = intersect(ray, node->right);
			if (left_hit.hit && right_hit.hit)
			{
				if (left_hit.distance < right_hit.distance)
				{
					return left_hit;
				}
				return right_hit;
			}
			if (left_hit.hit)
			{
				return left_hit;
			}
			else if (right_hit.hit)
			{
				return right_hit;
			}
			return hit;
		}
	}

public:
	Mesh(const char *path, Material material)
	{
		this->material = material;
		readMesh(path);
		cout << "Number of vertices: " << vertices.size() << endl;
		cout << "Number of triangles: " << faces.size() << endl;
	}

	void transform(glm::mat4 matrix)
	{
		for (size_t i = 0; i < vertices.size(); i++)
		{
			vertices[i] = matrix * vec4(vertices[i], 1);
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
		return intersect(ray, this->tree);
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
	Light(glm::vec3 position, glm::vec3 color) : position(position), color(color)
	{
	}
};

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
		// Shadow calculation
		glm::vec3 shadowCoeff = getShadow(Ray(point + geometricNormal * SECONDARY_RAY_COEFF, normalLight),
										  glm::length(lightPointVector));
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
		color = glm::vec3(0.0, 0.0, 0.0);
	}
	return color;
}
/**
 Function defining the scene
 */
void sceneDefinition(glm::vec3 camera_origin)
{

	Material red_specular;
	red_specular.diffuse = glm::vec3(1.0f, 0.1f, 0.1f);
	red_specular.ambient = glm::vec3(0.01f, 0.03f, 0.03f);
	red_specular.specular = glm::vec3(0.8);
	red_specular.shininess = 10.0;

	Material material_Refractive;
	material_Refractive.diffuse = glm::vec3(0.7f, 0.9f, 0.7f);
	material_Refractive.ambient = glm::vec3(0.07f, 0.09f, 0.07f);
	material_Refractive.specular = glm::vec3(0);
	material_Refractive.shininess = 0;
	material_Refractive.refracts = true;
	material_Refractive.refractiveIndex = 1.2f;
	material_Refractive.absorption = glm::vec3(0.5f, 0.1f, 0.2f); // green glass: absorbs red and blue

	Material material_reflecting;
	material_reflecting.diffuse = glm::vec3(0.2f, 0.2f, 1.0f);
	material_reflecting.ambient = glm::vec3(0.07f, 0.07f, 0.01f);
	material_reflecting.specular = glm::vec3(1.0f);
	material_reflecting.shininess = 70.0;
	material_reflecting.reflection = 1.0f;

	Material planeColorWhitish;
	planeColorWhitish.diffuse = glm::vec3(0.8f, 0.8f, 0.8f);
	planeColorWhitish.ambient = glm::vec3(0.01f);
	planeColorWhitish.specular = glm::vec3(0.1f);
	planeColorWhitish.shininess = 20.0;

	Material planeColorRed;
	planeColorRed.diffuse = glm::vec3(0.6f, 0.25f, 0.25f);
	planeColorRed.ambient = glm::vec3(0.1f, 0.0f, 0.0f);
	planeColorRed.specular = glm::vec3(0.2f);
	planeColorRed.shininess = 20.0;

	Material planeColorGreen;
	planeColorGreen.diffuse = glm::vec3(0.05f, 0.8f, 0.05f);
	planeColorGreen.ambient = glm::vec3(0.0f, 0.1f, 0.0f);
	planeColorGreen.specular = glm::vec3(0.2);
	planeColorGreen.shininess = 20.0;

	Material planeColorBlack;
	planeColorBlack.diffuse = glm::vec3(0.0f, 0.0f, 0.0f);
	planeColorBlack.ambient = vec3(2.0f);
	planeColorBlack.specular = glm::vec3(0.0f);
	planeColorBlack.shininess = 0.0;

	Material planeColorBlue;
	planeColorBlue.diffuse = glm::vec3(0.25f, 0.25f, 0.6f);
	planeColorBlue.ambient = glm::vec3(0.0f, 0.0f, 0.1f);
	planeColorBlue.specular = glm::vec3(0.2f);
	planeColorBlue.shininess = 30.0;

	Material yellowConeColor;
	yellowConeColor.diffuse = glm::vec3(0.6f, 0.6f, 0.0f);
	yellowConeColor.ambient = glm::vec3(0.1f, 0.1f, 0.0f);
	yellowConeColor.specular = glm::vec3(0.8f);
	yellowConeColor.shininess = 50;

	Material greenConeColor;
	greenConeColor.diffuse = glm::vec3(0.1f, 0.75f, 0.1f);
	greenConeColor.ambient = glm::vec3(0.00f, 0.2f, 0.0f);
	greenConeColor.specular = glm::vec3(0.05f);
	greenConeColor.shininess = 10;

	Material meshMaterial;
	meshMaterial.diffuse = glm::vec3(0.8f, 0.8f, 0.8f);
	meshMaterial.ambient = glm::vec3(0.05f, 0.05f, 0.05f);
	meshMaterial.specular = glm::vec3(0.2f);
	meshMaterial.shininess = 20.0f;

	Material texturedMaterial;
	texturedMaterial.texture = new ImageReader("./textures/cobblestone/diffuse.jpg");
	texturedMaterial.normalMap = new ImageReader("./textures/cobblestone/normal.jpg");
	texturedMaterial.roughnessMap = new ImageReader("./textures/cobblestone/rough.jpg");
	texturedMaterial.ambientOcclusionMap = new ImageReader("./textures/cobblestone/ao.jpg");
	texturedMaterial.ambient = vec3(0.05f);
	texturedMaterial.specular = glm::vec3(0.05f);
	texturedMaterial.shininess = 30.0f;
	texturedMaterial.textureScaling = glm::vec2(2.0f);

	Material earthTexture;
	earthTexture.texture = new ImageReader("./textures/earth.jpg");
	earthTexture.ambient = vec3(0.05f);
	earthTexture.specular = vec3(0.3f);
	earthTexture.shininess = 30.0f;

	// Polished tile floor: textured and slightly reflective
	Material tileFloor;
	tileFloor.texture = new ImageReader("./textures/tile072/Tiles_072_basecolor.png");
	tileFloor.normalMap = new ImageReader("./textures/tile072/Tiles_072_normal.png");
	tileFloor.roughnessMap =new ImageReader("./textures/tile072/Tiles_072_roughness.png");
	tileFloor.ambientOcclusionMap = new ImageReader("./textures/tile072/Tiles_072_ambientOcclusion.png");
	tileFloor.ambient = vec3(0.05f);
	tileFloor.specular = vec3(0.3f);
	tileFloor.shininess = 40.0f;
	tileFloor.reflection = 0.25f;
	tileFloor.textureScaling = glm::vec2(0.25f);

	// Brushed metal: textured, roughness-mapped and partially reflective
	Material metal;
	metal.texture = new ImageReader("./textures/metalDiffuse.jpg");
	metal.roughnessMap = new ImageReader("./textures/metalRoughness.hdr");
	metal.ambient = vec3(0.05f);
	metal.specular = vec3(0.9f);
	metal.shininess = 60.0f;
	metal.reflection = 0.35f;
	metal.textureScaling = glm::vec2(2.0f);

	Material pebbles;
	pebbles.texture = new ImageReader("./textures/pebbelsDiffuse.jpg");
	pebbles.normalMap = new ImageReader("./textures/pebbelsNormals.jpg");
	pebbles.ambient =vec3(0.05f);
	pebbles.specular = vec3(0.2f);
	pebbles.shininess = 20.0f;
	pebbles.textureScaling = glm::vec2(2.0f);

	// Coloured glass: absorption is what the glass removes per unit distance
	Material redGlass;
	redGlass.diffuse = glm::vec3(0.0f);
	redGlass.specular = glm::vec3(0.6f);
	redGlass.shininess = 120.0f;
	redGlass.refracts = true;
	redGlass.refractiveIndex = 1.5f;
	redGlass.absorption = glm::vec3(0.05f, 0.7f, 0.7f);

	Material blueGlass;
	blueGlass.diffuse = glm::vec3(0.0f);
	blueGlass.specular = glm::vec3(0.6f);
	blueGlass.shininess = 120.0f;
	blueGlass.refracts = true;
	blueGlass.refractiveIndex = 1.5f;
	blueGlass.absorption = glm::vec3(0.7f, 0.35f, 0.05f);

	Material amberGlass;
	amberGlass.diffuse = glm::vec3(0.0f);
	amberGlass.specular = glm::vec3(0.6f);
	amberGlass.shininess = 120.0f;
	amberGlass.refracts = true;
	amberGlass.refractiveIndex = 1.5f;
	amberGlass.absorption = glm::vec3(0.05f, 0.3f, 1.0f);

	Material clearGlass;
	clearGlass.diffuse = glm::vec3(0.0f);
	clearGlass.specular = glm::vec3(0.6f);
	clearGlass.shininess = 120.0f;
	clearGlass.refracts = true;
	clearGlass.refractiveIndex = 1.5f;
	clearGlass.absorption = glm::vec3(0.02f);

	// Absorbing medium without a surface: index 1 so rays pass straight through and are only attenuated
	Material smoke;
	smoke.diffuse = glm::vec3(0.0f);
	smoke.specular = glm::vec3(0.6f);
	smoke.shininess = 120.0f;
	smoke.refracts = true;
	smoke.refractiveIndex = 1.0f;
	smoke.absorption = glm::vec3(0.4f, 0.37f, 0.33f);
	smoke.specular = glm::vec3(0.0f);

	// Opaque colours for the ring of spheres
	Material ringYellow;
	ringYellow.diffuse = glm::vec3(0.9f, 0.8f, 0.1f);
	ringYellow.ambient = ringYellow.diffuse * 0.1f;
	ringYellow.specular = glm::vec3(0.6f);
	ringYellow.shininess = 40.0f;

	Material ringCyan;
	ringCyan.diffuse = glm::vec3(0.1f, 0.8f, 0.8f);
	ringCyan.ambient = ringCyan.diffuse * 0.1f;
	ringCyan.specular = glm::vec3(0.6f);
	ringCyan.shininess = 40.0f;

	Material ringMagenta;
	ringMagenta.diffuse = glm::vec3(0.8f, 0.2f, 0.8f);
	ringMagenta.ambient = ringMagenta.diffuse * 0.1f;
	ringMagenta.specular = glm::vec3(0.6f);
	ringMagenta.shininess = 40.0f;

	const float floorY = -3.0f;

	// Room: bigger box so that objects can be placed further from the camera
	glm::vec3 boxPoints[] = {
		glm::vec3(0, 0, -100),
		glm::vec3(0, 0, 42),
		glm::vec3(-19, 0, 0),
		glm::vec3(19, 0, 0),
		glm::vec3(0, floorY, 0),
		glm::vec3(0, 27, 0)};

	objects.push_back(new Plane(glm::vec3(camera_origin - boxPoints[0]), boxPoints[0], planeColorBlue));
	objects.push_back(new Plane(glm::vec3(camera_origin - boxPoints[1]), boxPoints[1], planeColorGreen));
	objects.push_back(new Plane(glm::vec3(camera_origin - boxPoints[2]), boxPoints[2], planeColorRed));
	objects.push_back(new Plane(glm::vec3(camera_origin - boxPoints[3]), boxPoints[3], planeColorBlue));
	objects.push_back(new Plane(glm::vec3(camera_origin - boxPoints[4]), boxPoints[4], tileFloor));
	objects.push_back(new Plane(glm::vec3(camera_origin - boxPoints[5]), boxPoints[5], planeColorBlack));

	// Centrepiece: big mirror sphere surrounded by a ring of small spheres,
	// alternating opaque colours and coloured glass
	const glm::vec3 ringCenter(0.0f, floorY, 24.0f);
	objects.push_back(new Sphere(4.0f, ringCenter + glm::vec3(0, 4.0f, 0), material_reflecting));

	Material ringMaterials[] = {
		red_specular, amberGlass,
		ringYellow, blueGlass,
		ringCyan, redGlass,
		ringMagenta, clearGlass};
	const int ringCount = 8;
	const float ringRadius = 7.5f;
	const float ringSphereRadius = 1.0f;
	for (int k = 0; k < ringCount; k++)
	{
		float angle = (k + 0.5f) * M_TWO_PI / ringCount;
		glm::vec3 position = ringCenter + glm::vec3(ringRadius * cos(angle), ringSphereRadius, ringRadius * sin(angle));
		objects.push_back(new Sphere(ringSphereRadius, position, ringMaterials[k]));
	}

	// Absorption vs thickness: same glass, growing radius -> darker and more saturated
	float rowRadii[] = {0.5f, 0.9f, 1.4f, 2.0f};
	glm::vec2 rowPositions[] = {{-2.2f, 7.0f}, {-3.9f, 8.0f}, {-6.4f, 9.5f}, {-10.0f, 11.5f}};
	for (int k = 0; k < 4; k++)
	{
		objects.push_back(new Sphere(rowRadii[k], glm::vec3(rowPositions[k].x, floorY + rowRadii[k], rowPositions[k].y), material_Refractive));
	}

	// Coloured glass cluster: spheres overlap in view, so colours filter each other
	// and their tinted shadows mix on the floor
	objects.push_back(new Sphere(1.5f, glm::vec3(4.5f, floorY + 1.5f, 8.0f), redGlass));
	objects.push_back(new Sphere(1.5f, glm::vec3(7.5f, floorY + 1.5f, 11.0f), blueGlass));
	objects.push_back(new Sphere(1.2f, glm::vec3(6.6f, floorY + 1.2f, 7.5f), amberGlass));

	// Absorbing medium: a ball of smoke around a textured sphere, raised on a pedestal
	// so it is visible above the glass spheres in front
	// (upright cone: the apex is moved to the given point, the base rests on the floor)
	Cone *smokePedestal = new Cone(yellowConeColor);
	smokePedestal->setTransformation(
		glm::translate(glm::mat4(1.0f), glm::vec3(10.0f, 3.2f, 20.0f)) *
		glm::scale(glm::mat4(1.0f), glm::vec3(1.6f, 3.2f - floorY, 1.6f)) *
		glm::rotate(glm::mat4(1.0f), (float)M_PI, glm::vec3(1, 0, 0)));
	objects.push_back(smokePedestal);
	objects.push_back(new Sphere(1.2f, glm::vec3(10.0f, 4.4f, 20.0f), pebbles));
	objects.push_back(new Sphere(2.6f, glm::vec3(10.0f, 4.4f, 20.0f), smoke));

	// Brushed metal sphere on a pedestal
	Cone *metalPedestal = new Cone(greenConeColor);
	metalPedestal->setTransformation(
		glm::translate(glm::mat4(1.0f), glm::vec3(-14.0f, 1.2f, 22.0f)) *
		glm::scale(glm::mat4(1.0f), glm::vec3(1.6f, 1.2f - floorY, 1.6f)) *
		glm::rotate(glm::mat4(1.0f), (float)M_PI, glm::vec3(1, 0, 0)));
	objects.push_back(metalPedestal);
	objects.push_back(new Sphere(2.2f, glm::vec3(-14.0f, 3.4f, 22.0f), metal));

	// Earth balanced on a cobblestone cone
	Cone *earthCone = new Cone(texturedMaterial);
	earthCone->setTransformation(
		glm::translate(glm::mat4(1.0f), glm::vec3(-11.0f, 3.0f, 33.0f)) *
		glm::scale(glm::mat4(1.0f), glm::vec3(2.5f, 3.0f - floorY, 2.5f)) *
		glm::rotate(glm::mat4(1.0f), (float)M_PI, glm::vec3(1, 0, 0)));
	objects.push_back(earthCone);
	Sphere *earth = new Sphere(2.25f, glm::vec3(-11.0f, 5.25f, 33.0f), earthTexture);
	earth->setTransformation(
		glm::rotate(
			glm::mat4(1.0f),
			glm::radians(260.0f),
			glm::vec3(0.2, 0.8, 0)));
	objects.push_back(earth);

	// Tall cobblestone cone at the back
	Cone *tallCone = new Cone(texturedMaterial);
	tallCone->setTransformation(
		glm::translate(glm::mat4(1.0f), glm::vec3(11.0f, 11.0f, 34.0f)) *
		glm::scale(glm::mat4(1.0f), glm::vec3(3.0f, 11.0f - floorY, 3.0f)) *
		glm::rotate(glm::mat4(1.0f), (float)M_PI, glm::vec3(1, 0, 0)));
	objects.push_back(tallCone);

	// Lights
	lights.push_back(new Light(glm::vec3(0, 20, 12), glm::vec3(7.0f)));
	lights.push_back(new Light(glm::vec3(-10, 8, 2), glm::vec3(2.5f)));
	lights.push_back(new Light(glm::vec3(10, 9, 28), glm::vec3(3.5f)));
}

int main(int argc, const char *argv[])
{

	clock_t t = clock(); // variable for keeping the time of the rendering

	int width = 1024;  // width of the image
	int height = 800; // height of the image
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

	for (int i = 0; i < width; i++)
		for (int j = 0; j < height; j++)
		{

			// Definition of the ray
			float pointX = leftEdge + i * pixel_width + pixel_width / 2;
			float pointY = topEdge - j * pixel_width - pixel_width / 2;

			glm::vec3 pixel_center(pointX, pointY, viewport_center.z);

			glm::vec3 direction = pixel_center - camera_origin;
			direction = glm::normalize(direction);
			Ray ray(camera_origin, direction); // ray traversal

			glm::vec3 color = toneMapping(trace_ray(ray));
			image.setPixel(i, j, color);
		}

	t = clock() - t;
	cout << "It took " << ((float)t) / CLOCKS_PER_SEC << " seconds to render the image." << endl;
	cout << "I could render at " << (float)CLOCKS_PER_SEC / ((float)t) << " frames per second." << endl;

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
