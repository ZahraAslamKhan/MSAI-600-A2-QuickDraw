import torch
from model_pancake import PancakeMLP
from model_tower import TowerMLP
from model_champion import ChampionMLP

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# Instantiate models
pancake = PancakeMLP()
tower = TowerMLP()
champion = ChampionMLP()

# Count parameters
print("Parameter Counts:")
print(f"Pancake Model: {count_parameters(pancake):,}")
print(f"Tower Model: {count_parameters(tower):,}")
print(f"Champion Model: {count_parameters(champion):,}")
