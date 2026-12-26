# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from exca import ConfDict
from neuraltrain.utils import run_grid

from ..main import TribeExperiment  # type: ignore
from .configs import mini_config #  light configs for test only 
from .defaults import default_config 
from .configs import base_config # this is to select 20 compressed layers from each extractor
GRID_NAME = "design_wholecortex_unimodal_wd0.1"

update = {
    "wandb_config.group": GRID_NAME,
    "data.neuro.projection": None, # skip projection to use parcellated data instead
    #"infra.slurm_partition": "only-one-gpu", # fix null partition
    "infra.timeout_min": 60 * 24* 2,          # 2 days ( QOS limit )
    "data.text_feature.batch_size":4,
    #"infra.workdir": None,# neuro data will not be cashed
    #"seed":34 ,  # random seed per model
}

grid = {# contains grid of the tribev1
    "data.study.names": ["Algonauts2025"], # Other studies can be added here to be considered # 1st point of coumunct with data
    #"data.text_feature.model_name": ["meta-llama/Llama-3.2-1B"],
    "data.features_to_use": [["text"], ["audio"], ["video"]],
    "brain_model_config.modality_dropout": [0.0],
    "brain_model_config.subject_embedding": [False],
    "brain_model_config.subject_layers.subject_dropout": [0.1],
    "optim.optimizer.kwargs.weight_decay": [0.1],
    "data.shuffle_val": [True],
    
    #"seed": [34, 35],
    #"data.layers_to_use": [[0, 0.2, 0.4, 0.6, 0.8, 1.],[0.5, 0.75, 1.0]] , #[[0, 0.5, 1], [0.5, 0.75, 1.0], [0.5, 1.], [0, 0.2, 0.4, 0.6, 0.8, 1.]],
    #"loss.name": ["MSELoss", "SmoothL1Loss"],#, "HuberLoss"
    #"data.layer_aggregation": ["mean", "group_mean"],
    #"brain_model_config.subject_embedding": [True, False],
    #"brain_model_config.time_pos_embedding": [True, False],
    #"brain_model_config.extractor_aggregation": ["cat", "sum", "stack"],
    #"brain_model_config.extractor_aggregation": ["sum", "stack"],
    #"brain_model_config.feature_aggregation": ["cat", "sum"], #????
    #"brain_model_config.layer_aggregation": ["mean", "cat"],
    #"brain_model_config.modality_dropout": [0.0, 0.2, 0.4],
}
#2 grid= {
   # "seed": [34, 35],
   # "loss.name": ["SmoothL1Loss"],
    #"data.layers_to_use": [[0, 0.2, 0.4, 0.6, 0.8, 1]],
    #"brain_model_config.modality_dropout": [0.4],
    #"brain_model_config.subject_embedding": [False],
    #"brain_model_config.subject_layers.subject_dropout": [0.1],
    #"optim.optimizer.kwargs.weight_decay": [0.01],
    #"data.shuffle_val": [True],
#}
#grid = {
   # "seed": [34, 35],
    #"loss.name": ["MSELoss"],
    #"data.layers_to_use": [[0.5, 0.75, 1.0]],
    #"brain_model_config.modality_dropout": [0.2],
   # "brain_model_config.subject_embedding": [True],
    #"brain_model_config.subject_layers.subject_dropout": [0.0],
    #"optim.optimizer.kwargs.weight_decay": [0.0],
    #"data.shuffle_val": [True],
#}


if __name__ == "__main__":
    #updated_config = ConfDict(default_config) # use default_config instead of mini_config
    updated_config = ConfDict(base_config) # use baseconfig
    updated_config.update(update)

    out = run_grid(
        TribeExperiment,
        GRID_NAME,
        updated_config,
        grid,
        job_name_keys=["wandb_config.name", "infra.job_name"],
        combinatorial=True, # Exhaustive grid search can be set to False since for tribe v1 logic it  will use random sampling as set below
        #n_randomly_sampled=5,#### for tribe v1 logic "ensembling"
        overwrite=False,
        dry_run=False,#True,#
        infra_mode="retry", #resubmit crashed jobs considering cashes, while for #infra_mode="force" :jobs were cancelled before starting
    )
