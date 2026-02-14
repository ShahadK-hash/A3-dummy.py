import random
import numpy as np
import torch as tr
import torch.nn.functional as F

# ---------------------------
# Task 4: Dummy Neural Network
# Requirements:
# - ONLY torch.nn.Linear layers (no activation layers)
# - DO NOT change loss function in main.py (CrossEntropyLoss)
# ---------------------------

seed = 4312328  # <<<<<<<<<<<<<<<< Your UPM ID Goes Here
random.seed(seed)
np.random.seed(seed)
tr.manual_seed(seed)

class DummyLinearNet(tr.nn.Module):
    def __init__(self):
        super().__init__()
        # A single linear classifier (logistic regression) is strong on FashionMNIST
        self.fc = tr.nn.Linear(784, 10, bias=True)
        self._init_weights()

    def _init_weights(self):
        # Xavier init works well for purely linear models
        tr.nn.init.xavier_uniform_(self.fc.weight)
        tr.nn.init.zeros_(self.fc.bias)

    def forward(self, x):
        return self.fc(x)

model = DummyLinearNet()

# Optimizer: Adam typically converges fast for this setup
optimizer = tr.optim.Adam(model.parameters(), lr=1e-2, weight_decay=1e-4)

# Objective Function [DO NOT CHANGE !]
loss_fn = tr.nn.CrossEntropyLoss()