import numpy as np
import sklearn
import random
import matplotlib.pyplot as plt

def reverse_3_pixles(input_pattern):
    print("Reversing pixles")
    output_pattern = input_pattern
    pixle = random.randint(0, 29)
    pixles_changed = []
    for index in range(0, 3):
        while(pixle in pixles_changed):
            pixle = random.randint(0, 29)
        pixles_changed.append(pixle)
        print("pixle changed: " + str(pixle))
        print(input_pattern[0][pixle])
        if input_pattern[0][pixle] == 1:
            output_pattern[0][pixle] = -1
        else:
            output_pattern[0][pixle] = 1
    return output_pattern
    

# Step 2 - Create vectors and normalize them
p1 = np.array([[1, -1, -1, -1, -1, 1,
      -1, 1, 1, 1, 1, -1,
      -1, 1, 1, 1, 1, -1,
      -1, 1, 1, 1, 1, -1, 
      1, -1, -1, -1,-1, 1]])

p2 = np.array([[1, 1, 1, 1, 1, 1,
      -1, 1, 1, 1, 1, 1,
      -1, -1, -1, -1, -1, -1,
      1, 1, 1, 1, 1, 1, 
      1, 1, 1, 1,1, 1]])

p3 = np.array([[-1, 1, 1, 1, 1, 1,
      -1, 1, 1, -1, -1, -1,
      -1, 1, 1, -1, 1, -1,
      1, -1, -1, 1, 1, -1, 
      1, 1, 1, 1, 1, -1]])

p1_norm = sklearn.preprocessing.normalize(p1).ravel()
p2_norm = sklearn.preprocessing.normalize(p2).ravel()
p3_norm = sklearn.preprocessing.normalize(p3).ravel()

# Step 3 - Create a weight matrix and set the expected outputs for the autoassociator
expected_output = np.array([p1.ravel(), p2.ravel(), p3.ravel()])
inputs = np.array([p1_norm, p2_norm, p3_norm])

weights = np.dot(expected_output.transpose(), inputs)
# print(weights)

print(np.dot(weights, p1_norm))

p1_noisy = reverse_3_pixles(p1)
print("Noisy first image")
print(p1_noisy)
p1_noisy = np.reshape(p1_noisy.ravel(), (5,6))
plt.imshow(p1_noisy)
p2 = np.reshape(p2.ravel(), (5,6))
plt.imshow(p2)
plt.show()