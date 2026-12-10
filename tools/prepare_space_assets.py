"""Prepares the downloaded models and textures for the space scene in main.cpp.

Run it from the project folder:   python tools/prepare_space_assets.py
It needs numpy, Pillow and DracoPy (pip install numpy pillow DracoPy).

The ray tracer loads OBJ meshes with one material each and JPEG/PNG textures without transparency,
so the downloads are converted to that. Everything is written to meshes/space and textures/space:

  meshes/Hubble Space Telescope (A).glb                         (NASA 3D Resources, Draco-compressed GLB)
      -> one OBJ per material, with the texture that belongs to it
  meshes/astronaut2/astronaut_3d_model.obj + _basecolor.jpg     (the astronaut; its OBJ is loaded as it is)
      -> 2k copy of the texture; astronaut_visor.obj: the gold visor of the helmet as a mesh of its own,
         so that the scene can make it a mirror
  textures/asteroid/moon_rock_01_4k.gltf                        (polyhaven.com)
      -> OBJ of its most detailed version, 2k copies of its textures
  meshes/chess1/Chess (1).obj                                   (the whole set in one file, 8-sided pieces)
      -> chess_*.obj: one OBJ per kind of piece, standing on y = 0 with one unit = one square,
         rounded by subdivision, hard edges bevelled
  meshes/chess2/chess.obj                                       (a second, more ornate set, already smooth)
      -> chess2_*.obj: the same, without the rounding
  meshes/chess1/Marble*_4K-JPG                                  (ambientcg.com)
      -> 2k copies (a 4k image takes 200 MB of memory once loaded)
  textures/other/2k_saturn_ring_alpha.png                       (solarsystemscope.com)
      -> separate colour and opacity images
  textures/other/earth.jpg + 2k_earth_clouds.jpg
      -> one image of the Earth with its clouds
"""
import json
import os
import struct
from collections import defaultdict

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

OUT_MESHES = "meshes/space"
OUT_TEXTURES = "textures/space"


# ---------------------------------------------------------------------------------------------
# glTF / GLB  ->  OBJ
# ---------------------------------------------------------------------------------------------

COMPONENT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
COUNT = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def load_gltf(path):
    """Returns the JSON part of a .gltf or .glb file and its binary buffers."""
    base = os.path.dirname(path)
    if path.lower().endswith(".glb"):
        data = open(path, "rb").read()
        _, _, length = struct.unpack_from("<4sII", data, 0)
        offset, js, bins = 12, None, []
        while offset < length:
            chunk_length, chunk_type = struct.unpack_from("<II", data, offset)
            offset += 8
            chunk = data[offset:offset + chunk_length]
            offset += chunk_length
            if chunk_type == 0x4E4F534A:  # "JSON"
                js = json.loads(chunk.decode("utf-8"))
            elif chunk_type == 0x004E4942:  # "BIN"
                bins.append(chunk)
        return js, bins
    js = json.load(open(path, encoding="utf-8"))
    bins = [open(os.path.join(base, b["uri"]), "rb").read() for b in js.get("buffers", [])]
    return js, bins


def view_bytes(js, bins, index):
    view = js["bufferViews"][index]
    start = view.get("byteOffset", 0)
    return bins[view["buffer"]][start:start + view["byteLength"]]


def accessor(js, bins, index):
    acc = js["accessors"][index]
    view = js["bufferViews"][acc["bufferView"]]
    dtype = np.dtype(COMPONENT[acc["componentType"]])
    n = COUNT[acc["type"]]
    start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
    stride = view.get("byteStride", 0)
    buffer = bins[view["buffer"]]
    if stride and stride != dtype.itemsize * n:
        return np.array([np.frombuffer(buffer, dtype, n, start + k * stride) for k in range(acc["count"])])
    return np.frombuffer(buffer, dtype, acc["count"] * n, start).reshape(acc["count"], n)


def local_matrix(node):
    if "matrix" in node:
        return np.array(node["matrix"], dtype=np.float64).reshape(4, 4).T
    m = np.eye(4)
    if "scale" in node:
        m = np.diag(list(node["scale"]) + [1.0]) @ m
    if "rotation" in node:
        x, y, z, w = node["rotation"]
        r = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 0],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 0],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y), 0],
            [0, 0, 0, 1]])
        m = r @ m
    if "translation" in node:
        t = np.eye(4)
        t[:3, 3] = node["translation"]
        m = t @ m
    return m


def world_matrices(js):
    """Matrix of every node of the scene, with the matrices of its parents applied."""
    result = {}

    def visit(index, parent):
        matrix = parent @ local_matrix(js["nodes"][index])
        result[index] = matrix
        for child in js["nodes"][index].get("children", []):
            visit(child, matrix)

    for root in js["scenes"][js.get("scene", 0)]["nodes"]:
        visit(root, np.eye(4))
    return result


def read_primitive(js, bins, primitive):
    """Positions, triangles, normals and texture coordinates of one part of a mesh."""
    extension = primitive.get("extensions", {}).get("KHR_draco_mesh_compression")
    if extension:
        import DracoPy
        mesh = DracoPy.decode(view_bytes(js, bins, extension["bufferView"]))
        positions = np.asarray(mesh.points, dtype=np.float64).reshape(-1, 3)
        faces = np.asarray(mesh.faces, dtype=np.int64).reshape(-1, 3)
        normals = np.asarray(mesh.normals, dtype=np.float64).reshape(-1, 3) if mesh.normals is not None and len(mesh.normals) else None
        uvs = np.asarray(mesh.tex_coord, dtype=np.float64).reshape(-1, 2) if mesh.tex_coord is not None and len(mesh.tex_coord) else None
        return positions, faces, normals, uvs
    attributes = primitive["attributes"]
    positions = accessor(js, bins, attributes["POSITION"]).astype(np.float64)
    if "indices" in primitive:
        faces = accessor(js, bins, primitive["indices"]).astype(np.int64).reshape(-1, 3)
    else:
        faces = np.arange(len(positions), dtype=np.int64).reshape(-1, 3)
    normals = accessor(js, bins, attributes["NORMAL"]).astype(np.float64) if "NORMAL" in attributes else None
    uvs = accessor(js, bins, attributes["TEXCOORD_0"]).astype(np.float64) if "TEXCOORD_0" in attributes else None
    return positions, faces, normals, uvs


def convert_gltf(path, name, node_filter=None):
    """Writes one OBJ per material. All parts share one normalisation: centred at the origin,
    largest dimension 1. Texture coordinates are flipped vertically (glTF has v = 0 at the top)."""
    js, bins = load_gltf(path)
    parts = {}  # material index -> list of (positions, faces, normals, uvs)
    for node_index, matrix in world_matrices(js).items():
        node = js["nodes"][node_index]
        if "mesh" not in node or (node_filter and node_filter not in node.get("name", "")):
            continue
        normal_matrix = np.linalg.inv(matrix[:3, :3]).T
        for primitive in js["meshes"][node["mesh"]]["primitives"]:
            positions, faces, normals, uvs = read_primitive(js, bins, primitive)
            positions = positions @ matrix[:3, :3].T + matrix[:3, 3]
            if normals is not None:
                normals = normals @ normal_matrix.T
                normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-20)
            if np.linalg.det(matrix[:3, :3]) < 0:  # a mirrored transformation flips the winding
                faces = faces[:, ::-1]
            parts.setdefault(primitive.get("material", -1), []).append((positions, faces, normals, uvs))

    everything = np.concatenate([p[0] for group in parts.values() for p in group])
    low, high = everything.min(0), everything.max(0)
    center = 0.5 * (low + high)
    scale = 1.0 / (high - low).max()

    for order, (material_index, group) in enumerate(sorted(parts.items()), 1):
        suffix = f"_{order}" if len(parts) > 1 else ""
        obj_path = f"{OUT_MESHES}/{name}{suffix}.obj"
        triangles = 0
        with open(obj_path, "w", newline="\n") as f:
            f.write(f"# converted from {os.path.basename(path)}\n")
            offset = 1
            for positions, faces, normals, uvs in group:
                for p in (positions - center) * scale:
                    f.write(f"v {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")
                if uvs is not None:
                    for t in uvs:
                        f.write(f"vt {t[0]:.6f} {1.0 - t[1]:.6f}\n")
                if normals is not None:
                    for n in normals:
                        f.write(f"vn {n[0]:.5f} {n[1]:.5f} {n[2]:.5f}\n")
                for a, b, c in faces + offset:
                    if uvs is not None and normals is not None:
                        f.write(f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}\n")
                    elif uvs is not None:
                        f.write(f"f {a}/{a} {b}/{b} {c}/{c}\n")
                    elif normals is not None:
                        f.write(f"f {a}//{a} {b}//{b} {c}//{c}\n")
                    else:
                        f.write(f"f {a} {b} {c}\n")
                offset += len(positions)
                triangles += len(faces)
        line = f"  {obj_path}: {triangles} triangles"

        # The texture stored inside the file (GLB) is written next to the mesh
        if material_index >= 0:
            texture = js["materials"][material_index].get("pbrMetallicRoughness", {}).get("baseColorTexture")
            image = js["images"][js["textures"][texture["index"]]["source"]] if texture else None
            if image is not None and "bufferView" in image:
                extension = {"image/png": ".png", "image/jpeg": ".jpg"}.get(image.get("mimeType"), ".bin")
                texture_path = f"{OUT_TEXTURES}/{name}{suffix}{extension}"
                open(texture_path, "wb").write(view_bytes(js, bins, image["bufferView"]))
                line += f", texture {texture_path}"
        print(line)


# ---------------------------------------------------------------------------------------------
# Chess set: split into pieces, then round them
# ---------------------------------------------------------------------------------------------

def read_objects(path):
    """Vertex positions of an OBJ file and, for every object in it, its faces as triangles."""
    positions, objects, current = [], {}, None
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "v":
                positions.append([float(x) for x in parts[1:4]])
            elif parts[0] == "o":
                current = objects.setdefault(parts[1], [])
            elif parts[0] == "f" and current is not None:
                corners = [int(token.split("/")[0]) - 1 for token in parts[1:]]
                for k in range(1, len(corners) - 1):  # quads and polygons become fans of triangles
                    current.append((corners[0], corners[k], corners[k + 1]))
    return np.array(positions), {name: np.array(faces) for name, faces in objects.items()}


def standing_piece(positions, faces, square):
    """One piece cut out of the set: standing on y = 0 around the y axis, one square of the board = one unit."""
    used = np.unique(faces)
    points = positions[used]
    low, high = points.min(0), points.max(0)
    # The axis of the piece goes through the centre of its round base (its lowest vertices)
    base = points[points[:, 1] < low[1] + 0.1 * (high[1] - low[1])]
    axis = 0.5 * (base.min(0) + base.max(0))
    points = (points - np.array([axis[0], low[1], axis[2]])) / square
    remap = np.zeros(len(positions), dtype=np.int64)
    remap[used] = np.arange(len(used))
    return points, remap[faces]


def clean(V, F):
    """Welds vertices at the same position, drops degenerate and repeated triangles."""
    uniq, inverse = np.unique(np.round(V, 5), axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    faces, seen = [], set()
    for f in inverse[F]:
        key = tuple(sorted(f))
        if len(set(f)) < 3 or key in seen:
            continue
        seen.add(key)
        if np.linalg.norm(np.cross(uniq[f[1]] - uniq[f[0]], uniq[f[2]] - uniq[f[0]])) < 1e-10:
            continue
        faces.append(f)
    return uniq.copy(), np.array(faces)


def edge_map(F):
    """For every edge (pair of vertex indices, smaller first) the triangles that contain it."""
    edges = defaultdict(list)
    for i, f in enumerate(F):
        for k in range(3):
            a, b = int(f[k]), int(f[(k + 1) % 3])
            edges[(min(a, b), max(a, b))].append(i)
    return edges


def find_creases(V, F, degrees):
    """Edges that must stay sharp: more than `degrees` between their two triangles, or not exactly two triangles."""
    normals = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-20)
    limit = np.cos(np.radians(degrees))
    return {edge for edge, faces in edge_map(F).items()
            if len(faces) != 2 or np.dot(normals[faces[0]], normals[faces[1]]) < limit}


def subdivide(V, F, creases):
    """One step of Loop subdivision: every triangle becomes four. Smooth parts follow the usual rules;
    a crease is only smoothed along itself (an 8-sided rim becomes a circle but stays a sharp rim);
    vertices where three or more creases meet stay where they are."""
    edges = edge_map(F)
    crease_neighbours = defaultdict(list)
    for a, b in creases:
        crease_neighbours[a].append(b)
        crease_neighbours[b].append(a)
    neighbours = defaultdict(set)
    for a, b in edges:
        neighbours[a].add(b)
        neighbours[b].add(a)

    new_V = list(V)
    for v in range(len(V)):  # the old vertices move
        k = len(crease_neighbours[v])
        if k >= 3:
            continue
        if k == 2:
            a, b = crease_neighbours[v]
            new_V[v] = 0.75 * V[v] + 0.125 * (V[a] + V[b])
            continue
        ring = list(neighbours[v])
        n = len(ring)
        if n < 3:
            continue
        beta = 3.0 / 16.0 if n == 3 else 3.0 / (8.0 * n)
        new_V[v] = (1.0 - n * beta) * V[v] + beta * V[ring].sum(0)

    midpoint = {}
    for (a, b), faces in edges.items():  # one new vertex per edge
        if (a, b) in creases or len(faces) != 2:
            p = 0.5 * (V[a] + V[b])
        else:
            opposite = [int(x) for f in faces for x in F[f] if x != a and x != b]
            p = 0.375 * (V[a] + V[b]) + 0.125 * (V[opposite[0]] + V[opposite[1]])
        midpoint[(a, b)] = len(new_V)
        new_V.append(p)

    def mid(a, b):
        return midpoint[(min(a, b), max(a, b))]

    new_F = []
    for f in F:
        a, b, c = int(f[0]), int(f[1]), int(f[2])
        ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
        new_F += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]

    new_creases = set()
    for a, b in creases:  # both halves of a crease are creases
        m = midpoint[(a, b)]
        new_creases.add((min(a, m), max(a, m)))
        new_creases.add((min(b, m), max(b, m)))
    return np.array(new_V), np.array(new_F), new_creases


def corner_normals(V, F, creases):
    """Normals that are smooth everywhere except across creases: one normal for every group of
    triangles around a vertex that are connected through smooth edges."""
    face_normal = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])  # its length weights by area
    edges = edge_map(F)
    around = defaultdict(list)
    for i, f in enumerate(F):
        for v in f:
            around[int(v)].append(i)

    normals = []
    corner_index = np.zeros((len(F), 3), dtype=np.int64)
    for v, faces in around.items():
        parent = {f: f for f in faces}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for f in faces:
            for u in F[f]:
                u = int(u)
                edge = (min(u, v), max(u, v))
                if u == v or edge in creases:
                    continue
                for g in edges[edge]:
                    if g != f and g in parent:
                        parent[find(f)] = find(g)
        groups = defaultdict(list)
        for f in faces:
            groups[find(f)].append(f)
        for members in groups.values():
            total = face_normal[members].sum(0)
            length = np.linalg.norm(total)
            normals.append(total / length if length > 0 else np.array([0.0, 1.0, 0.0]))
            for f in members:
                corner_index[f, list(F[f]).index(v)] = len(normals) - 1
    return np.array(normals), corner_index


def write_piece(obj_path, comment, V, F, creases):
    normals, corner = corner_normals(V, F, creases)
    with open(obj_path, "w", newline="\n") as out:
        out.write(f"# {comment}\n")
        for p in V:
            out.write(f"v {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")
        for p in normals:
            out.write(f"vn {p[0]:.5f} {p[1]:.5f} {p[2]:.5f}\n")
        for f, c in zip(F, corner):
            out.write(f"f {f[0] + 1}//{c[0] + 1} {f[1] + 1}//{c[1] + 1} {f[2] + 1}//{c[2] + 1}\n")
    print(f"  {obj_path}: {len(F)} triangles, height {V[:, 1].max():.3f}")


def convert_chess(path, sharp_levels=2, smooth_levels=1):
    """First set: the pieces have only 8 sides, so they are rounded by subdivision. The hard edges of
    the model (rims, the points of the crowns) are kept sharp for the first levels only and are rounded
    by the last one: that leaves them a narrow rounded bevel, like the edges of a real object. An edge
    that stays perfectly sharp has no surface that could catch a highlight, and looks cut out of paper."""
    wanted = {"Pawn_": "pawn", "Rook": "rook", "Knight": "knight", "Bishop.001": "bishop", "Queen": "queen", "King.001": "king"}
    positions, objects = read_objects(path)
    # Size of one square: the playing field is the object Chess_Board.003
    board = positions[np.unique(objects["Chess_Board.003"])]
    square = (board[:, 0].max() - board[:, 0].min()) / 8.0

    for source_name, name in wanted.items():
        V, F = clean(*standing_piece(positions, objects[source_name], square))
        creases = find_creases(V, F, 52.0)  # the sides of an 8-sided ring meet at 45 degrees and must become smooth
        for _ in range(sharp_levels):
            V, F, creases = subdivide(V, F, creases)
        for _ in range(smooth_levels):
            V, F, _ = subdivide(V, F, set())

        # A rounded 8-sided ring ends up inside the original one: widen the piece so that the
        # circle passes through the original corners again
        V[:, 0] /= 0.902
        V[:, 2] /= 0.902
        V[:, 1] -= V[:, 1].min()
        write_piece(f"{OUT_MESHES}/chess_{name}.obj",
                    f"from {os.path.basename(path)}, rounded with {sharp_levels} + {smooth_levels} levels of Loop subdivision", V, F, set())


def convert_chess2(path, size=1.18):
    """Second set: already smooth. Its pieces are smaller for their board, so they are enlarged to
    the size of the first set."""
    wanted = {"piyon_Cylinder.001": "pawn", "kale_Cylinder.002": "rook", "at_Cylinder.004": "knight",
              "fil_Cylinder": "bishop", "vezir_Cylinder.007": "queen", "sah_Cylinder.006": "king"}
    positions, objects = read_objects(path)
    # Size of one square: the playing field is the object Cube.001_Cube.003
    board = positions[np.unique(objects["Cube.001_Cube.003"])]
    square = (board[:, 0].max() - board[:, 0].min()) / 8.0

    for source_name, name in wanted.items():
        faces = objects[source_name]
        if name == "pawn":
            # this object holds all eight pawns in a row along x: keep the first one
            centers = positions[faces].mean(1)[:, 0]
            faces = faces[centers < centers.min() + 0.75 * square]
        V, F = clean(*standing_piece(positions, faces, square))
        V *= size
        write_piece(f"{OUT_MESHES}/chess2_{name}.obj", f"from chess2/{os.path.basename(path)}", V, F, find_creases(V, F, 38.0))


# ---------------------------------------------------------------------------------------------
# Astronaut: the visor of the helmet as its own mesh
# ---------------------------------------------------------------------------------------------

def extract_visor(obj_path, texture_path, out_path, lift=0.004):
    """The astronaut is one mesh with one texture, on which the visor is only painted gold. This finds
    the triangles of the visor (gold in the texture, on the front of the helmet, connected to each other)
    and writes them as a separate mesh, lifted a little off the surface so that it lies in front of the
    painted one. Returns (positions, triangles) of the visor."""
    v, vt, vn, fv, ft, fn = [], [], [], [], [], []
    with open(obj_path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("v "):
                v.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("vt "):
                vt.append([float(x) for x in line.split()[1:3]])
            elif line.startswith("vn "):
                vn.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("f "):
                corners = [token.split("/") for token in line.split()[1:4]]
                fv.append([int(c[0]) - 1 for c in corners])
                ft.append([int(c[1]) - 1 for c in corners])
                fn.append([int(c[2]) - 1 for c in corners])
    v, vt, vn, fv, ft, fn = np.array(v), np.array(vt), np.array(vn), np.array(fv), np.array(ft), np.array(fn)

    # Colour of every triangle: the texture at the middle of the triangle (v = 0 is the bottom row)
    size = 2048
    texture = np.asarray(Image.open(texture_path).convert("RGB").resize((size, size), Image.LANCZOS), dtype=np.float32) / 255.0
    uv = vt[ft].mean(1)
    colour = texture[np.clip(((1.0 - uv[:, 1]) * size).astype(int), 0, size - 1), np.clip((uv[:, 0] * size).astype(int), 0, size - 1)]
    centers = v[fv].mean(1)
    height = v[:, 1].max() - v[:, 1].min()
    gold = (colour[:, 0] > 0.5) & (colour[:, 0] > 1.25 * colour[:, 1]) & (colour[:, 1] > 1.3 * colour[:, 2])
    gold &= (centers[:, 1] > v[:, 1].min() + 0.8 * height) & (centers[:, 2] > 0.0)  # the helmet, from the front

    # Triangles on both sides of every edge
    edge_faces = defaultdict(list)
    for i, f in enumerate(fv):
        for k in range(3):
            a, b = int(f[k]), int(f[(k + 1) % 3])
            edge_faces[(min(a, b), max(a, b))].append(i)
    neighbours = [[] for _ in range(len(fv))]
    for faces in edge_faces.values():
        if len(faces) == 2:
            neighbours[faces[0]].append(faces[1])
            neighbours[faces[1]].append(faces[0])

    def components(mask):
        """Groups of connected triangles among those where mask is true, largest first."""
        label = np.full(len(fv), -1)
        groups = []
        for start in np.flatnonzero(mask):
            if label[start] >= 0:
                continue
            label[start] = len(groups)
            stack, members = [start], []
            while stack:
                i = stack.pop()
                members.append(i)
                for j in neighbours[i]:
                    if mask[j] and label[j] < 0:
                        label[j] = len(groups)
                        stack.append(j)
            groups.append(members)
        return sorted(groups, key=len, reverse=True)

    visor = np.zeros(len(fv), dtype=bool)
    visor[components(gold)[0]] = True
    # Specks inside the visor that are not gold in the texture (painted highlights) belong to it too:
    # every group of other triangles that is small and lies inside the bounds of the visor
    low, high = centers[visor].min(0), centers[visor].max(0)
    inside = ~visor & np.all((centers >= low) & (centers <= high), axis=1)
    for group in components(inside):
        if len(group) < 0.05 * visor.sum():
            visor[group] = True

    faces = np.flatnonzero(visor)
    used = np.unique(fv[faces])
    # Smooth normal of every vertex: the average of the normals the file gives its corners
    normal = np.zeros_like(v)
    np.add.at(normal, fv[faces].reshape(-1), vn[fn[faces].reshape(-1)])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-20)
    remap = np.zeros(len(v), dtype=np.int64)
    remap[used] = np.arange(len(used))
    with open(out_path, "w", newline="\n") as out:
        out.write(f"# visor of {os.path.basename(obj_path)}, lifted {lift} off the surface\n")
        for i in used:
            p = v[i] + lift * normal[i]
            out.write(f"v {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")
        for i in used:
            out.write(f"vn {normal[i][0]:.5f} {normal[i][1]:.5f} {normal[i][2]:.5f}\n")
        for f in remap[fv[faces]] + 1:
            out.write(f"f {f[0]}//{f[0]} {f[1]}//{f[1]} {f[2]}//{f[2]}\n")
    print(f"  {out_path}: {len(faces)} triangles")
    return v[used], remap[fv[faces]]


# ---------------------------------------------------------------------------------------------
# Textures
# ---------------------------------------------------------------------------------------------

def resized(source, target, size):
    Image.open(source).convert("RGB").resize((size, size), Image.LANCZOS).save(target, quality=92)
    print(f"  {target}")


def convert_textures():
    for kind in ("diff", "nor_gl", "rough", "ao"):
        resized(f"textures/asteroid/textures/moon_rock_01_{kind}_4k.jpg", f"{OUT_TEXTURES}/moon_rock_01_{kind}_2k.jpg", 2048)
    for marble in ("Marble009",):
        for kind in ("Color", "NormalGL", "Roughness"):
            resized(f"meshes/chess1/{marble}_4K-JPG/{marble}_4K_{kind}.jpg", f"{OUT_TEXTURES}/{marble.lower()}_{kind.lower()}_2k.jpg", 2048)

    resized("meshes/astronaut2/astronaut_3d_model_basecolor.jpg", f"{OUT_TEXTURES}/astronaut_basecolor_2k.jpg", 2048)

    # Saturn's rings: the renderer's image loader keeps only RGB, so the transparency goes to its own image
    ring = Image.open("textures/other/2k_saturn_ring_alpha.png").convert("RGBA")
    ring.convert("RGB").save(f"{OUT_TEXTURES}/saturn_ring_color.png")
    ring.getchannel("A").convert("RGB").save(f"{OUT_TEXTURES}/saturn_ring_alpha.png")
    print(f"  {OUT_TEXTURES}/saturn_ring_color.png, saturn_ring_alpha.png")

    # The Earth with its clouds painted on (blended in linear light, thin clouds left out)
    earth = Image.open("textures/other/earth.jpg").convert("RGB")
    clouds = Image.open("textures/other/2k_earth_clouds.jpg").convert("L").resize(earth.size, Image.LANCZOS)
    surface = (np.asarray(earth, dtype=np.float32) / 255.0) ** 2.2
    cover = (np.asarray(clouds, dtype=np.float32) / 255.0)[..., None]
    cover = np.clip((cover - 0.25) / 0.75, 0, 1) ** 1.4 * 0.8
    blended = surface * (1.0 - cover) + 0.85 * cover
    Image.fromarray((np.clip(blended, 0, 1) ** (1 / 2.2) * 255 + 0.5).astype(np.uint8)).save(f"{OUT_TEXTURES}/earth_clouds.jpg", quality=93)
    print(f"  {OUT_TEXTURES}/earth_clouds.jpg")


if __name__ == "__main__":
    os.makedirs(OUT_MESHES, exist_ok=True)
    os.makedirs(OUT_TEXTURES, exist_ok=True)
    convert_gltf("meshes/Hubble Space Telescope (A).glb", "hubble")
    convert_gltf("textures/asteroid/moon_rock_01_4k.gltf", "moon_rock_01", node_filter="LOD0")
    convert_chess("meshes/chess1/Chess (1).obj")
    convert_chess2("meshes/chess2/chess.obj")
    extract_visor("meshes/astronaut2/astronaut_3d_model.obj", "meshes/astronaut2/astronaut_3d_model_basecolor.jpg",
                  f"{OUT_MESHES}/astronaut_visor.obj")
    convert_textures()
