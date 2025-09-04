from mdp import Action, MDP
from simulator import Simulator
from typing import Dict, List, Tuple
import numpy as np

from copy import deepcopy

def get_states(mdp: MDP):
    states = []
    for row in range(mdp.num_row):
        for col in range(mdp.num_col):
            if mdp.board[row][col] != "WALL":
                states.append((row,col))
    return states

def empty_board(num_rows=3, num_cols=4, value=None):
    return [[value for _ in range(num_cols)] for _ in range(num_rows)]

# ^^^ my helper functions ^^^

def value_iteration(mdp: MDP, U_init, epsilon=10 ** (-3)):
    V = U_init
    states = get_states(mdp)
    threshold = epsilon * (1 - mdp.gamma) / mdp.gamma
    while (True):
        U = deepcopy(V)
        delta = 0
        for s in states:
            reward = float(mdp.get_reward(s))
            if s in mdp.terminal_states: V[s[0]][s[1]] = reward
            else:
                max_sum = -np.inf
                for a in mdp.actions:
                    sum = 0
                    for p, _a in zip(mdp.transition_function[a], mdp.actions): # p = probability of action '_a' given chosen action 'a'
                        t = mdp.step(s,_a)
                        sum += p * U[t[0]][t[1]]
                    max_sum = max(sum, max_sum)
                V[s[0]][s[1]] = reward + mdp.gamma * max_sum
            delta = max(delta, abs(V[s[0]][s[1]] - U[s[0]][s[1]]))
        if delta < threshold: return U


def get_policy(mdp: MDP, U):
    policy = empty_board(mdp.num_row, mdp.num_col, None)
    states = get_states(mdp)
    for s in states:
        if s in mdp.terminal_states: continue
        max_value = -np.inf
        for a in mdp.actions:
            t = mdp.step(s,a)
            value = U[t[0]][t[1]]
            if value > max_value:
                max_value = value
                action = a
        policy[s[0]][s[1]] = action
    return policy


def policy_evaluation(mdp: MDP, policy):
    U = empty_board(mdp.num_row, mdp.num_col, 0)
    states = get_states(mdp)
    n = len(states)
    M = np.zeros((n,n))
    B = np.zeros(n)
    for i, s in enumerate(states):
        B[i] = float(mdp.get_reward(s))
        M[i][i] += 1
        if s in mdp.terminal_states: continue
        policy_action = policy[s[0]][s[1]]
        for p, a in zip(mdp.transition_function[policy_action], mdp.actions):  # p = probability of action 'a' given chosen policy action
            t = mdp.step(s,a)
            j = states.index(t)
            M[i][j] -= mdp.gamma * p
    X = np.linalg.solve(M, B)
    for i, s in enumerate(states):
        U[s[0]][s[1]] = X[i]
    return U


def policy_iteration(mdp: MDP, policy_init):
    policy = empty_board(mdp.num_row, mdp.num_col, None)
    for row in range(mdp.num_row):
        for col in range(mdp.num_col):
            if policy_init[row][col] != None:
                policy[row][col] = Action(policy_init[row][col])
    states = get_states(mdp)
    while True:
        U = policy_evaluation(mdp, policy)
        unchanged = True
        for s in states:
            if s in mdp.terminal_states: continue
            policy_action = policy[s[0]][s[1]]
            policy_sum = 0
            for p, a in zip(mdp.transition_function[policy_action], mdp.actions): # p = probability of action 'a' given chosen policy action
                t = mdp.step(s,a)
                policy_sum += p * U[t[0]][t[1]]
            max_sum = -np.inf
            for a in mdp.actions:
                sum = 0
                for p, _a in zip(mdp.transition_function[a], mdp.actions): # p = probability of action '_a' given chosen action 'a'
                    t = mdp.step(s,_a)
                    sum += p * U[t[0]][t[1]]
                if sum > max_sum:
                    max_sum = sum
                    action = a
            if max_sum > policy_sum:
                policy[s[0]][s[1]] = action
                unchanged = False
        if unchanged: return policy



def mc_algorithm(sim, num_episodes, gamma, num_rows=3, num_cols=4,
                 actions=[Action.UP, Action.DOWN, Action.LEFT, Action.RIGHT],
                 policy=None):
    value_lists = {}
    for episode in sim.replay(num_episodes):
        episode = reversed(list(episode))
        episode_values = {}
        value = 0
        for s, r, _, _ in episode: # s, r = state, reward (for each step in episode)
            value = gamma * value + r
            episode_values[s] = value
        for s in episode_values.keys(): # s = state
            if s not in value_lists.keys(): value_lists[s] = []
            value_lists[s].append(episode_values[s])
    
    V = empty_board(num_rows, num_cols, 0)
    for s, v in value_lists.items(): # s = state, v = list of values
        V[s[0]][s[1]] = float(np.mean(v))
            
    return V
