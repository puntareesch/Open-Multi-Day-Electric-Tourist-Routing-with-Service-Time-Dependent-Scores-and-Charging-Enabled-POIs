# Descriptions
This folder contains scripts used in "An Open Multi-Day Electric Tourist Routing Problem with Service-Time-Dependent Satisfaction and Charging-Enabled Points of Interest" by Puntaree Srichaiyan, Kantapong Niyomphon, Parida Jewpanya and Warisa Nakkiew.

# Data
`data.xlsx`, The sheet Params lists the node type, time window, breakpoint, maximum service time, satisfaction slopes and charging rate of each node. The sheets Distance, Travel_time and h list the distance, travel time and energy consumption per unit distance between nodes.

# Gurobi
`gurobi_ttdp.py` builds the MILP model and solves it with Gurobi.

# PSO
`pso_ttdp.py` runs the proposed PSO with the random-key decoder.

# Requirements
The packages are listed in `requirements.txt`. A Gurobi license is required for `gurobi_ttdp.py`.
