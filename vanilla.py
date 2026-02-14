import random
import numpy as np
import torch as tr
import torch.nn.functional as F

# ---------------------------
# Task 5: Real Neural Network
# Requirements:
# - Layers must be ONLY torch.nn.Linear
# - You MAY use non-linear activation functions (as functions)
# - DO NOT change loss function (CrossEntropyLoss)
# ---------------------------

seed = 4312328  # <<<<<<<<<<<<<<<< Your UPM ID Goes Here
random.seed(seed)
np.random.seed(seed)
tr.manual_seed(seed)

class VanillaMLP(tr.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = tr.nn.Linear(784, 256, bias=True)
        self.fc2 = tr.nn.Linear(256, 128, bias=True)
        self.fc3 = tr.nn.Linear(128, 10, bias=True)
        self._init_weights()

    def _init_weights(self):
        # Kaiming init fits ReLU-family activations
        tr.nn.init.kaiming_normal_(self.fc1.weight, nonlinearity='relu')
        tr.nn.init.zeros_(self.fc1.bias)

        tr.nn.init.kaiming_normal_(self.fc2.weight, nonlinearity='relu')
        tr.nn.init.zeros_(self.fc2.bias)

        # Output layer: Xavier is a safe default
        tr.nn.init.xavier_uniform_(self.fc3.weight)
        tr.nn.init.zeros_(self.fc3.bias)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)  # logits
        return x

model = VanillaMLP()

# Optimizer: AdamW tends to generalize well
optimizer = tr.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)

# Objective Function [DO NOT CHANGE !]
loss_fn = tr.nn.CrossEntropyLoss()