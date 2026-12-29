import math
import numpy as np
import os
import sys
import torch
import torch.nn as nn
from models import *

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ml.simnet_meta import write_metadata

loaded_model_name = sys.argv[1]

simnet = torch.load(loaded_model_name, map_location='cpu')
simnet.eval()

traced_script_module = torch.jit.trace(simnet, torch.rand(1, context_length * inst_length))
output = traced_script_module(torch.ones(1, context_length * inst_length))
print(output)
out_path = loaded_model_name + '.pt'
traced_script_module.save(out_path)
task = sys.argv[2] if len(sys.argv) > 2 else os.environ.get("SIMNET_MODEL_TASK", "regression")
meta_path = write_metadata(out_path, task=task, framework="torchscript")
print("Wrote metadata", meta_path)
