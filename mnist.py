import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2

# our data is held in a csv file
import csv

# MNIST is a dataset of 70,000 images of handwritten numbers 0-9, used as an introductory machine
# learning problem

# initialize the lists that we will store our data in
inputs = []
labels = []

# most datasets are split into a training dataset that the network sees and is trained on, and 
# a test/validation dataset that the network does not see. this is done to see how accurate the
# network would be on data outside of the training dataset. for now we will just be using the 
# training dataset
with open("mnist_train.csv", 'r') as file:
    csv_reader = csv.reader(file)
    for row in csv_reader: # read in file row by row
        row = [float(x) for x in row] # values are all strings, convert them to numbers
        
        labels.append(row[0]) # the first value in the row is the label 0-9
        inputs.append(row[1:]) # the other 784 (28x28) values are the pixel values of the image 0-255

# convert our data into a datatype the library can understand
inputs = torch.tensor(inputs, dtype=torch.float32) / 255 # generally neural networks don't work well with large inputs or outputs, 
                                                         # so we normalize values to be 0-1
labels = torch.tensor(labels, dtype=torch.int64)
labels = F.one_hot(labels, 10).to(torch.float32) # convert labels to one hot, much more suited for a classification task
                                                 # 0 => [1,0,0,...0]
                                                 # 1 => [0,1,0,...0]
                                                 # 2 => [0,0,1,...0]
                                                 # ...
                                                 # 10 => [0,0,0,...1]

input_size = 28 * 28
output_size = 10

# this network has multiple layers. generally more layers with more nodes result in a more powerful network, but runs into the issues
# of being more computationally expensive to train and more likely to overfit. overfitting means the network does well on the data
# you train it on and not very well on related data that you didn't train it on 
network = nn.Sequential(  
    nn.Linear(input_size, 512), # this layer outputs 512 values, this is called the "hidden layer" since it's not the output or input 
                                # layer. you can have multiple hidden layers, just add more layers to the network
    nn.ReLU(), # ReLU is commonly used because of how fast it is
    nn.Linear(512, output_size),
    nn.Softmax(), # Softmax converts the output of the network into probabilities, good for our classification task
)

loss_function = nn.BCELoss()
optimizer = torch.optim.SGD(network.parameters(), lr=0.1) # SGD -> stochastic gradient descent, applies the gradient to the network
                                                          #        with no modification unlike other optimizers like Adam


for epoch in range(20): # a loop over all the data in the dataset is called an "epoch"
    
    batch_size = 100 # it's faster to train on multiple data samples at once, but it's not possible to train
                     # on the entire dataset at once. the amount of data we train on at a time is called the 
                     # batch size

    # normally you would shuffle the dataset every epoch to minimize bias from the ordering of the data, for now we won't do that

    for batch, batch_start in enumerate(range(0, len(inputs), batch_size)):
        input_samples = inputs[batch_start : batch_start+batch_size] # get the inputs for the batch
        label_samples = labels[batch_start : batch_start+batch_size] # get the outputs for the batch

        network_output = network(input_samples)
        loss = loss_function(network_output, label_samples)

        optimizer.zero_grad() # need to clear the optimizer of weight changes
        loss.backward() # calculates weight changes to minimize loss
        optimizer.step() # applies weight changes to neural network

    if epoch % 1 == 0: # check network performance every 1 epochs, can be more if you are doing more epochs
        network_output = network(inputs)
        predicted_labels = torch.argmax(network_output, dim=-1) # argmax gets the index of the largest value in the list. we assume this
                                                                # is what the network is classifying the input as. we do dim=-1 because
                                                                # we want to argmax over each output
        correct = (predicted_labels == torch.argmax(labels, dim=-1)).sum().item()
        accuracy = correct / len(inputs)
        print(f"{round(100*accuracy,2)}%")


# take a look at the data and network, remember how the first row in the dataset is an image of a 5
output = network(inputs[0])
print("INPUT\n", inputs[0])
print("LABEL\n", labels[0])
print("OUTPUT\n", output)

'''
LABEL
 tensor([0., 0., 0., 0., 0., 1., 0., 0., 0., 0.])
OUTPUT
 tensor([1.2148e-04, 1.4054e-06, 3.4617e-04, 3.1342e-02, 1.1733e-08, 9.6800e-01,
        2.1357e-06, 1.3424e-04, 2.6786e-05, 2.4042e-05],
       grad_fn=<SoftmaxBackward0>)


small or large values are in scientific notation, notice how the network's output for '5' is '9.6800e-01',
or 9.68 x 10^-1 = 0.968, very close to 1. this means the network is pretty confident the input is a picture
of a 5

to actually evaluate the performance of the network, you would test its accuracy on a dataset that you did 
not train it on
'''
