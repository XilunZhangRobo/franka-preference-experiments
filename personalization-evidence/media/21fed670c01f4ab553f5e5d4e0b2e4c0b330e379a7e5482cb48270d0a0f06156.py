pickup_y = -174
shelf_y = 50
height = 50
yaw = 0
rise = 19
for source_x, destination_x in [(0, -255), (-255, 0), (255, 255)]:
    move(source_x, pickup_y, destination_x, shelf_y, height, yaw, rise)
