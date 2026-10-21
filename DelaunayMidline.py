import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import Delaunay
from scipy.interpolate import splprep, splev
from matplotlib.collections import LineCollection


import concave_hull


right_cones = [
    [3, 5],
    [0, 6],
    [-2, 6],
    [-6, 4],
    [-7, 0],
    [-6, -1], 
    [1, -2],
    [4, 1],
    [3, 3],
    
]

left_cones = [
    [-2, 3],
    [-3, 3],
    [-4, 2],
    [-5, 0],
    [1, -1],
    [-2, -1],
    [1, 2],
    [-1, 3],
    [2, 1]
]

right_cones = np.array(right_cones)

left_cones = np.array(left_cones)


all_cones = np.concat((right_cones, left_cones))


tri = Delaunay(all_cones)

triangles = tri.simplices

right_indexes = len(right_cones) - 1

ok_indices = np.array([], dtype = np.int32)

for i in range(len(triangles)):
    triangle = triangles[i]
    if triangle[0] <= right_indexes and triangle[1] <= right_indexes and triangle[2] <= right_indexes:
        continue
    if triangle[0] > right_indexes and triangle[1] > right_indexes and triangle[2] > right_indexes:
        continue
    
    ok_indices = np.append(ok_indices, i)

filtered_triangles = triangles[ok_indices]


midpoints = np.empty((0, 2))

def find_edges(points, threshold):
    edges = [(points[0], points[1]), (points[0], points[2]), (points[1], points[2])]
    out = []
    for edge in edges:
        if edge[0] <= threshold and edge[1] > threshold or edge[1] <= threshold and edge[0] > threshold:
            out.append(np.array(edge))
    
    return out[0], out[1]

for triangle in filtered_triangles:
    points = all_cones[triangle]
    edge1, edge2 = find_edges(triangle, right_indexes)
    centroid = np.mean(points, axis=0)
    
    midpoint1 = np.mean(all_cones[edge1], axis=0)
    midpoint2 = np.mean(all_cones[edge2], axis=0)
    
   
    midpoints = np.vstack((midpoints, midpoint1, midpoint2))

midpoints = np.unique(midpoints, axis=0)
hull = concave_hull.concave_hull(midpoints, concavity=2.0)
path_points = hull
path_points = np.vstack((path_points, path_points[0]))


x_points = path_points[:, 0]
y_points = path_points[:, 1]

spline, w = splprep((x_points, y_points), s=0, per=True)
t_range = np.linspace(0, 1, 200)
x_smooth, y_smooth = splev(t_range, spline)

right_hull = concave_hull.concave_hull(right_cones, concavity=2.0)
right_hull = np.vstack((right_hull, right_hull[0]))
right_x_points = right_hull[:, 0]
right_y_points = right_hull[:, 1]

left_hull = concave_hull.concave_hull(left_cones, concavity=2.0)
left_hull = np.vstack((left_hull, left_hull[0]))
left_x_points = left_hull[:, 0]
left_y_points = left_hull[:, 1]

right_spline, w = splprep((right_x_points, right_y_points), s=0, per=True)
right_t_range = np.linspace(0, 1, 200)
right_x_smooth, right_y_smooth = splev(right_t_range, right_spline)

left_spline, w = splprep((left_x_points, left_y_points), s=0, per=True)
left_t_range = np.linspace(0, 1, 200)
left_x_smooth, left_y_smooth = splev(left_t_range, left_spline)


def angle(v1, v2):
    v1_u = v1 / np.linalg.norm(v1)
    v2_u = v2/np.linalg.norm(v2)
    dot = np.clip(np.dot(v1_u, v2_u), -1, 1)
    radians = np.arccos(dot)
    return radians

angles = np.array([angle([x_smooth[i] - x_smooth[i-1], y_smooth[i] - y_smooth[i-1]], [x_smooth[i-1] - x_smooth[i-2], y_smooth[i-1] - y_smooth[i-2]]) for i in range(2, len(x_smooth))])

angles = np.concat((np.zeros(2), angles))
angles_normalized = (angles - np.min(angles)) / (np.max(angles) - np.min(angles))

fig, ax = plt.subplots()

ax.scatter(right_cones[:, 0], right_cones[:, 1], color='orange')
ax.plot(right_x_smooth, right_y_smooth, color='orange')

ax.scatter(left_cones[:, 0], left_cones[:, 1], color='blue')
ax.plot(left_x_smooth, left_y_smooth, color='blue')

#ax.scatter(x_smooth, y_smooth, c=angles_normalized, cmap='plasma')
ax.scatter(path_points[:, 0], path_points[:, 1], color='red')
ax.plot(x_smooth, y_smooth, color='red')

#ax.triplot(all_cones[:, 0], all_cones[:, 1], filtered_triangles, color='red')

plt.show()