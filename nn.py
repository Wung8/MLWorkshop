
class SimpleLayer: # assume num_outputs = 1
    def __init__(self, num_inputs):
        self.bias = 0
        self.weights = []
        for i in range(num_inputs):
            self.weights.append(0)

        #self.weights = [0 for i in range(num_inputs)]

    def setWeights(self, weights, bias):
        self.bias = bias
        self.weights = weights
        
    def forward(self, inputs):
        output = 0
        for i in range(len(inputs)):
            output += inputs[i] * self.weights[i]
        return output + self.bias
    
        # return sum([inputs[i] * self.weights[i] for i in range(len(inputs))]) + self.bias

class SimpleReLU: # assume inputs is just a single value
    def __init__(self):
        pass

    def forward(self, inputs):
        if inputs < 0:
            return 0
        else:
            return inputs
        
        # return max(0, inputs)

class Layer:
    def __init__(self, num_inputs, num_outputs):
        self.bias = 0
        self.weights = []
        for i in range(num_outputs):
            weights = []
            for j in range(num_inputs):
                weights.append(0)
            self.weights.append(weights)

        #self.weights = [[0 for i in range(num_inputs)] for j in range(num_outputs)]

    def setWeights(self, weights, bias):
        self.bias = bias
        self.weights = weights
        
    def forward(self, inputs):
        outputs = []
        for i in range(len(self.weights)):
            weights = self.weights[i]
            output = 0
            for j in range(len(inputs)):
                output += inputs[j] * weights[j]
            outputs.append(output + self.bias[i])
        return outputs
    
        # return [sum([inputs[i] * self.weights[j][i] for i in range(len(inputs))]) + self.bias[j] for j in range(len(self.weights))]

class ReLU:
    def __init__(self):
        pass

    def forward(self, inputs):
        output = []
        for inp in inputs:
            if inp <= 0:
                output.append(0)
            else:
                output.append(inp)
        return output
        
        # return [max(0, i) for i in inputs]

class XORNetwork:
    def __init__(self):
        self.layer1 = Layer(3,2)
        self.layer2 = Layer(2,1)
        self.activation = ReLU()

        self.layer1.setWeights([[-1,1], [1,-1]], [0,0])
        self.layer2.setWeights([[1,1]], [0])
    
    def forward(self, inputs):
        x = self.layer1.forward(inputs)
        x = self.activation.forward(x)
        x = self.layer2.forward(x)
        out = self.activation.forward(x)
        return out


if __name__ == "__main__":
    inputs = [
        [0,0], [1,0], [0,1], [1,1]
    ]
    network = XORNetwork()
    for inp in inputs:
        out = network.forward(inp)
        print(inp, out)
