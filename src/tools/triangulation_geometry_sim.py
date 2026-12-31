import numpy as np 
import matplotlib.pyplot as plt


# Creating two 2D points in two camera views and triangulating them to get the 3D point 

# Given two 2D points in two camera views
x1, y1 = 0, 0 # x and y coordinates of the first camera view
x2, y2 = 0, 0 # x and y coordinates of the second camera view 

# Create two planes in the 3D space to represent the two camera views
# Camera center points
cam1_x, cam1_y, cam1_z = 0, 0, 0 # Camera 1 at the origin
cam2_x, cam2_y, cam2_z = 100,100,100  # Camera 2 at (1, 0, 0)

#Define camera pitch, yaw, and roll (rotation) angles in degrees
# Pitch: Rotation around the x-axis
# Yaw: Rotation around the z-axis
# Roll: Rotation around the y-axis
cam1_pitch, cam1_yaw, cam1_roll = 90, 45, 0
cam2_pitch, cam2_yaw, cam2_roll = 0, 0, 0

#Then plot a rectangle 2D plane in the 3D space using the camera center positions and rotations
view_width = 150
view_height = 100

# Plotting the camera views
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')

# Create a rectangle plane for the first camera view 
# Using the camera center position and the view width and height
rect1 = np.array([  [cam1_x - view_width/2, cam1_y - view_height/2, cam1_z],
                    [cam1_x + view_width/2, cam1_y - view_height/2, cam1_z],
                    [cam1_x + view_width/2, cam1_y + view_height/2, cam1_z],
                    [cam1_x - view_width/2, cam1_y + view_height/2, cam1_z],
                    [cam1_x - view_width/2, cam1_y - view_height/2, cam1_z]])

rect2 = np.array([  [cam2_x - view_width/2, cam2_y - view_height/2, cam2_z],
                    [cam2_x + view_width/2, cam2_y - view_height/2, cam2_z],
                    [cam2_x + view_width/2, cam2_y + view_height/2, cam2_z],
                    [cam2_x - view_width/2, cam2_y + view_height/2, cam2_z],
                    [cam2_x - view_width/2, cam2_y - view_height/2, cam2_z]])
# Now add the camera rotation to the rectangle plane with the camera pitch and yaw angles
# Create a rotation matrix based on camera pitch and yaw angles
# Pitch rotation matrix (along x-axis)
pitch_R1 = np.array( [[1, 0, 0],
                     [0, np.cos(np.radians(cam1_pitch)), -np.sin(np.radians(cam1_pitch))],
                     [0, np.sin(np.radians(cam1_pitch)), np.cos(np.radians(cam1_pitch))]])

# Yaw rotation matrix (along z-axis)
yaw_R1 = np.array([[np.cos(np.radians(cam1_yaw)), -np.sin(np.radians(cam1_yaw)), 0],
                  [np.sin(np.radians(cam1_yaw)), np.cos(np.radians(cam1_yaw)), 0],
                  [0, 0, 1]])

# Roll rotation matrix (along y-axis)
roll_R1 = np.array([[np.cos(np.radians(cam1_roll)), 0, np.sin(np.radians(cam1_roll))],
                   [0, 1, 0],
                   [-np.sin(np.radians(cam1_roll)), 0, np.cos(np.radians(cam1_roll))]])

pitch_R2 = np.array( [[1, 0, 0],
                     [0, np.cos(np.radians(cam2_pitch)), -np.sin(np.radians(cam2_pitch))],
                     [0, np.sin(np.radians(cam2_pitch)), np.cos(np.radians(cam2_pitch))]])

# Yaw rotation matrix (along z-axis)
yaw_R2 = np.array([[np.cos(np.radians(cam2_yaw)), -np.sin(np.radians(cam2_yaw)), 0],
                  [np.sin(np.radians(cam2_yaw)), np.cos(np.radians(cam2_yaw)), 0],
                  [0, 0, 1]])

# Roll rotation matrix (along y-axis)
roll_R2 = np.array([[np.cos(np.radians(cam2_roll)), 0, np.sin(np.radians(cam2_roll))],
                   [0, 1, 0],
                   [-np.sin(np.radians(cam2_roll)), 0, np.cos(np.radians(cam2_roll))]])

# Rotate the rectangle plane using the pitch matrix
rect1 = np.dot(rect1, pitch_R1)
rect2 = np.dot(rect2, pitch_R2)
# Rotate the rectangle plane using the yaw matrix after the pitch rotation
rect1 = np.dot(rect1, yaw_R1)
rect2 = np.dot(rect2, yaw_R2)
# Rotate the rectangle plane using the roll matrix after the yaw rotation
rect1 = np.dot(rect1, roll_R1)
rect2 = np.dot(rect2, roll_R2)


# Plot the rectangle plane
ax.plot(rect1[:, 0], rect1[:, 1], rect1[:, 2], 'r-')
ax.plot(rect2[:, 0], rect2[:, 1], rect2[:, 2], 'b-')
#Plot center of rectangle (camera position) in black as well as the positioin text in the plot
ax.scatter(cam1_x, cam1_y, cam1_z, c='k', marker='o')
ax.scatter(cam2_x, cam2_y, cam2_z, c='k', marker='o')

# Printing out the camera positions in the plot
# ax.text(cam1_x, cam1_y, cam1_z, "(%.1f, %.1f, %.1f)" % (cam1_x, cam1_y, cam1_z))
# ax.text(cam2_x, cam2_y, cam2_z, "(%.1f, %.1f, %.1f)" % (cam2_x, cam2_y, cam2_z))


# Ploting the two 2D points with respect to the camera views (origin located at the camera center)
# The 2D point is on the same plane as the camera view after all the rotations
# First calculate the new 2D point after the rotations
x1, y1 = cam1_x + x1, cam1_y + y1
x2, y2 = cam2_x + x2, cam2_y + y2
point1 = np.array([x1, y1, cam1_z])
point2 = np.array([x2, y2, cam2_z])

# Points rotation along with rectangle plane
point1 = np.dot(point1, pitch_R1)
point2 = np.dot(point2, pitch_R2)
point1 = np.dot(point1, yaw_R1)
point2 = np.dot(point2, yaw_R2)
point1 = np.dot(point1, roll_R1)
point2 = np.dot(point2, roll_R2)

# Plot the 2D points
ax.scatter(point1[0], point1[1], point1[2], c='r', marker='o')
ax.scatter(point2[0], point2[1], point2[2], c='b', marker='o')
  
# Connect a black dotted line between the two 2D points
# ax.plot([point1[0], point2[0]], [point1[1], point2[1]], [point1[2], point2[2]], 'k--') 


# Calculate the normal vector to the rectangle plane
normal_vector1 = np.cross(rect1[1] - rect1[0], rect1[2] - rect1[0])
normal_vector2 = np.cross(rect2[1] - rect2[0], rect2[2] - rect2[0])


# if they intersect, then calculate the intersection point
# The intersection point is the point on the normal vector from plane 2 which has the same z position as the normal vector from plane 1



# plot the noraml vector that is crossing the points
ax.quiver(point1[0], point1[1], point1[2], normal_vector1[0], normal_vector1[1], normal_vector1[2], color='r')
ax.quiver(point2[0], point2[1], point2[2], normal_vector2[0], normal_vector2[1], normal_vector2[2], color='b')

# Draw a point on plane 2 which has the same x position as x2 which its normal vector intersects with the normal vector of plane 1
x_intersection = (normal_vector1[0] / normal_vector1[1]) * (y2 - point1[1]) + point1[0]
y_intersection = y2
z_intersection = (normal_vector1[2] / normal_vector1[1]) * (y2 - point1[1]) + point1[2]
triangulated_point_1 = np.array([x_intersection, y_intersection, z_intersection])
# Draw a point on plane 2 which has the same y position as x2 which its normal vector intersects with the normal vector of plane 1
x2_intersection = x2
y2_intersection = (normal_vector1[1] / normal_vector1[0]) * (x2_intersection - point1[0]) + point1[1]
z2_intersection = (normal_vector1[2] / normal_vector1[0]) * (x2_intersection - point1[0]) + point1[2]
triangulated_point_2 = np.array([x2_intersection, y2_intersection, z2_intersection])
# Middle point between the two intersection points
triangulated_point = np.array([(triangulated_point_1[0] + triangulated_point_2[0]) / 2, (triangulated_point_1[1] + triangulated_point_2[1]) / 2, (triangulated_point_1[2] + triangulated_point_2[2]) / 2])

# Plot the intersection point on plane 2
ax.scatter(x_intersection, y_intersection, z_intersection, c='purple', marker='o')
ax.scatter(x2_intersection, y2_intersection, z2_intersection, c='purple', marker='o')
sphere_point2 = ax.scatter(triangulated_point[0], triangulated_point[1], triangulated_point[2], c='g', marker='o')


# Calculate the projection of the intersection point on plane 2
projection_point1 = np.array([x_intersection, y_intersection, cam2_z])
projection_point2 = np.array([x2_intersection, y2_intersection, cam2_z])
ax.scatter (projection_point1[0], projection_point1[1], projection_point1[2], c='purple', marker='o')
ax.scatter (projection_point2[0], projection_point2[1], projection_point2[2], c='purple', marker='o')
# Create a point which is the middle of the two projection points
projection_point = np.array([(projection_point1[0] + projection_point2[0]) / 2, (projection_point1[1] + projection_point2[1]) / 2, (projection_point1[2] + projection_point2[2]) / 2])
ax.scatter(projection_point[0], projection_point[1], projection_point[2], c='g', marker='o')

# Connect the two purple points with black dotted line
ax.plot([projection_point1[0], triangulated_point_1[0]], [projection_point1[1], triangulated_point_1[1]], [projection_point1[2], triangulated_point_1[2]], 'k--')
ax.plot([projection_point2[0], triangulated_point_2[0]], [projection_point2[1], triangulated_point_2[1]], [projection_point2[2], triangulated_point_2[2]], 'k--')
ax.plot([projection_point[0], triangulated_point[0]], [projection_point[1], triangulated_point[1]], [projection_point[2], triangulated_point[2]], 'k--')
# Plot the text corresponding of coordinates of the projection point on plane 2
# ax.text(projection_point[0], projection_point[1], projection_point[2], "(%.1f, %.1f, %.1f)" % (projection_point[0], projection_point[1], projection_point[2]))
# ax.text(triangulated_point[0], triangulated_point[1], triangulated_point[2], "(%.1f, %.1f, %.1f)" % (triangulated_point[0], triangulated_point[1], triangulated_point[2]))


# plot the point on the normal vector from plane 2 which has the same z position as the normal vector from plane 1
sphere_point1 = ax.scatter(point2[0],point2[1], triangulated_point[2], c='b', marker='o')

# Plot a line between sphere_point1 and sphere_point2
# sphere_distance = ax.plot([point2[0], triangulated_point[0]], [point2[1], triangulated_point[1]], [point1[2], triangulated_point[2]], 'k--')

sphere_point = ([point2[0],point2[1], triangulated_point[2]])
distance = np.linalg.norm(triangulated_point - sphere_point)
# Add a middle point between the triangulated point and sphere point
blimp_point = np.array([(triangulated_point[0] + sphere_point[0]) / 2, (triangulated_point[1] + sphere_point[1]) / 2, (triangulated_point[2] + sphere_point[2]) / 2]) 
ax.scatter(blimp_point[0], blimp_point[1], blimp_point[2], c='k', marker='o')
ax.text(blimp_point[0], blimp_point[1], blimp_point[2], "(%.1f, %.1f, %.1f)Error: (%.1f)" % (blimp_point[0], blimp_point[1], blimp_point[2],distance))
# Calculate sphere distance


# Draw a sphere has the center at the triangulated point and the radius is the distance between the triangulated point and the normal vector from plane 2
u = np.linspace(0, 2 * np.pi, 100)
v = np.linspace(0, np.pi, 100)
x = blimp_point[0] + distance * np.outer(np.cos(u), np.sin(v))
y = blimp_point[1] + distance * np.outer(np.sin(u), np.sin(v))
z = blimp_point[2] + distance * np.outer(np.ones(np.size(u)), np.cos(v))
ax.plot_surface(x, y, z, color='g', alpha=0.5)



ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Z')

# Equal limits for all axes
ax.set_aspect('equal')
# Show the plot
plt.show()

# Printing out the table
# First print the positions and rotations of the cameras
print("#" * 50)
print("Blimp is located at:")
print("Position: (%.1f, %.1f, %.1f)" % (blimp_point[0], blimp_point[1], blimp_point[2]))
print("Error: %.1f" % distance)

print("#" * 50)
print("Camera 1:")
print("Position: (x=%.1f, y=%.1f, z=%.1f)" % (cam1_x, cam1_y, cam1_z))
print("Rotation: Pitch=%.1f, Yaw=%.1f, Roll=%.1f" % (cam1_pitch, cam1_yaw, cam1_roll))
print("Camera 2:")
print("Position: (x=%.1f, y=%.1f, z=%.1f)" % (cam2_x, cam2_y, cam2_z))
print("Rotation: Pitch=%.1f, Yaw=%.1f, Roll=%.1f" % (cam2_pitch, cam2_yaw, cam2_roll))
print("#" * 50)

# Then print the triangulated point and the intersection points

print("Intersection Point 1 (same y as point2):")
print("Position: (%.1f, %.1f, %.1f)" % (x_intersection, y_intersection, z_intersection))
print("Intersection Point 2 (same x as point2):")
print("Position: (%.1f, %.1f, %.1f)" % (x2_intersection, y2_intersection, z2_intersection))
print("Projection middle Point:") 
print("Position: (%.1f, %.1f, %.1f)" % (projection_point[0], projection_point[1], projection_point[2]))



