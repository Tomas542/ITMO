# Load and save pth files


# Import of modules
import os
import random

import numpy
import torch


def saveParameters(model, optimizer, scheduler, num_epoch, path, generator=None):
    # Save parameters
    
    checkpoint = {}
    checkpoint['model']     = model.state_dict()
    checkpoint['optimizer'] = optimizer.state_dict()
    checkpoint['scheduler'] = scheduler[0].state_dict()
    checkpoint['num_epoch'] = num_epoch
    checkpoint['rng']       = {
        'python': random.getstate(),
        'numpy': numpy.random.get_state(),
        'torch': torch.get_rng_state(),
        'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    if generator is not None:
        checkpoint['generator'] = generator.get_state()
    
    if not os.path.exists(path):
        os.makedirs(path)
    
    torch.save(checkpoint, os.path.join(path, ''.join(['lab6_model_', str(num_epoch).zfill(4), '.pth'])))
    
def loadParameters(model, optimizer, scheduler, path, generator=None):
    # Load parameters

    checkpoint = torch.load(path, weights_only=False)
    
    model.load_state_dict(checkpoint['model'])
    optimizer.load_state_dict(checkpoint['optimizer'])
    scheduler[0].load_state_dict(checkpoint['scheduler'])

    rng = checkpoint.get('rng')
    if rng is not None:
        random.setstate(rng['python'])
        numpy.random.set_state(rng['numpy'])
        torch.set_rng_state(rng['torch'])
        if rng.get('cuda') is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(rng['cuda'])
    if generator is not None and 'generator' in checkpoint:
        generator.set_state(checkpoint['generator'])
    
    return checkpoint['num_epoch']