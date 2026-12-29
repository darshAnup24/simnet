import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
from itertools import product
import pickle
import glob
import os
from models import context_length, inst_length
np.random.seed(0)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ml.simnet_meta import write_metadata

if len(sys.argv) < 3:
    print("Usage: %s input_dir output_dir" % sys.argv[0])
    sys.exit()
    
input_dir = sys.argv[1]
output_dir = sys.argv[2]

files = glob.glob("%s/*.pt" % input_dir)
files.sort(key=os.path.getmtime)

for loaded_model_name in files:
    simnet = torch.load(loaded_model_name, map_location='cpu')
    simnet.eval()

    traced_script_module = torch.jit.trace(simnet, torch.rand(1, context_length * inst_length))
    output = traced_script_module(torch.ones(1, context_length * inst_length))
    print(type(simnet),output)
    out_path = "%s/%s.pt" % (output_dir,os.path.basename(loaded_model_name))
    traced_script_module.save(out_path)
    task = sys.argv[3] if len(sys.argv) > 3 else os.environ.get("SIMNET_MODEL_TASK", "regression")
    meta_path = write_metadata(out_path, task=task, framework="torchscript")
    print("Wrote metadata", meta_path)
