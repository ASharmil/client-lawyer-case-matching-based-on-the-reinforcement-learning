import gymnasium as gym
from gymnasium import spaces
import numpy as np

class CaseMatchingEnv(gym.Env):
    def __init__(self, cases, advocates, history, max_budget=500):
        super(CaseMatchingEnv, self).__init__()
        
        self.cases = cases
        self.advocates = advocates
        self.history = history

        # Clean column names
        self.cases.columns = self.cases.columns.str.strip().str.lower()
        self.advocates.columns = self.advocates.columns.str.strip().str.lower()
        self.history.columns = self.history.columns.str.strip().str.lower()

        # Compute expertise levels before filtering
        self._compute_expertise_levels()

        # Filter advocates by budget
        self.advocates = self.advocates[self.advocates['charge_per_hour'] <= max_budget].reset_index(drop=True)

        self.current_case_idx = 0
        self.min_complexity = self.cases['complexity'].min()
        self.max_complexity = self.cases['complexity'].max()

        self.observation_space = spaces.Box(low=0, high=1, shape=(7,), dtype=np.float32)
        self.action_space = spaces.Discrete(len(self.advocates))

    def _compute_expertise_levels(self):
        """
        Compute the expertise level for each advocate based on success rate from history.
        """
        expertise_dict = {}
        for advocate_id in self.advocates['id']:
            history = self.history[self.history['advocate_id'] == advocate_id]
            total_cases = len(history)
            successful_cases = len(history[history['outcome'] == 1])  # assuming 1 = success
            expertise_level = successful_cases / total_cases if total_cases > 0 else 0.0
            expertise_dict[advocate_id] = expertise_level

        # Map to advocate DataFrame
        self.advocates['expertise_level'] = self.advocates['id'].map(expertise_dict)

    def reset(self, seed=None, options=None):
        self.current_case_idx = 0
        return self._get_observation(), {}

    def _get_observation(self):
        case = self.cases.iloc[self.current_case_idx]
        complexity_norm = 0.5 if self.max_complexity == self.min_complexity else (case['complexity'] - self.min_complexity) / (self.max_complexity - self.min_complexity)
        budget_norm = case['budget'] / 20000.0  # assuming max budget 20000

        return np.array([
            complexity_norm,
            *self._one_hot(case['type']),
            budget_norm,
            0.0  # placeholder for future info (e.g., success rate)
        ], dtype=np.float32)

    def _one_hot(self, domain):
        domains = ['Family', 'Criminal', 'Civil', 'Corporate']
        return [1.0 if d.lower() == domain.lower() else 0.0 for d in domains]

    def step(self, action):
        case = self.cases.iloc[self.current_case_idx]
        advocate = self.advocates.iloc[action]
        reward = self._calculate_reward(case, advocate)
        self.current_case_idx += 1
        done = self.current_case_idx >= len(self.cases)
        obs = self._get_observation() if not done else np.zeros(7, dtype=np.float32)
        return obs, reward, done, False, {}

    def _calculate_reward(self, case, advocate):
        domain_match = 1.0 if case['type'].lower() == advocate['domain'].lower() else 0.0
        expertise_bonus = advocate['expertise_level']
        budget_factor = case['budget'] / 20000.0

        outcome = self.history[
            (self.history['case_id'] == case['id']) & (self.history['advocate_id'] == advocate['id'])
        ]
        if not outcome.empty:
            return 1.0 if outcome['outcome'].values[0] == 1 else -1.0

        return 0.4 * domain_match + 0.4 * expertise_bonus + 0.2 * budget_factor
