pickup_x = [-255, 0, 255]
shelf_x = [-255, 0, 255]
# Pack the house-study proof in the rigid sleeve, then the recipe and bus map.
for source, destination in [(1, 0), (0, 1), (2, 2)]:
    move(pickup_x[source], -174, shelf_x[destination], 50, 50, 0, 19)
