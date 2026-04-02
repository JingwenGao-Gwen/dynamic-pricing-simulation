# Dynamic Pricing System Simulation and Strategy Analysis

## Project Overview
This project studies a threshold-based dynamic pricing problem in a queueing system.  
Customers arrive according to a Poisson process and decide whether to join the queue based on their utility and waiting cost.  
The main objective is to determine the optimal threshold tau at which the service price switches from a low price to a high price, in order to maximize long-run average revenue.

## Core Idea
- Queue length q is observable
- Price p switches between a low price and a high price
- The arrival rate depends on the probability that customer utility exceeds impatience cost
- The system is modeled as a birth-death process
- We compare different utility distributions and waiting-cost functions

## My Work
- Built and tested simulation / analytical workflow in Python
- Compared threshold policies under different assumptions
- Analyzed stationary revenue and mean recurrence time
- Visualized results and summarized model behavior across cases

## Files
- `notebooks/Maximum revenue vs tau.ipynb`: main analysis notebook
- `notebooks/Revised cases.ipynb`: revised case analysis
- `slides/presentation-1.pdf`: project presentation with model setup and baseline cases
- `slides/presentation-2.pdf`: revised presentation with updated cases and interpretations
- UCB Learning Algorithm implementation via C++

## Key Topics
- Threshold pricing policy
- Queueing system (M/M/1 style setting)
- Revenue optimization
- Utility-based customer entry decision
- Logistic / Exponential / Uniform utility cases
- Mean recurrence time analysis

## Notes
This repository is a public portfolio version prepared for academic and internship application purposes.
