# =============================================================================
# This file contains code derived from the following third-party projects.
#
#   [rsl_rl / legged_gym]
#     License  : BSD-3-Clause
#     Copyright: Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
#
#   [DreamWaQ]
#     URL      : https://github.com/Manaro-Alpha/DreamWaQ
#
# =============================================================================

from __future__ import annotations

import os
import statistics
import time
import torch
from collections import deque

from rsl_rl.runners import OnPolicyRunner
from rsl_rl.utils.logger import Logger

from agent_rl.rsl_rl.env import VecEnv
from agent_rl.rsl_rl.algorithms import PPODreamWaq
from agent_rl.rsl_rl.modules import ActorCriticDreamWaq


class OnPolicyDreamWaqRunner(OnPolicyRunner):
    """On-policy runner dreamwaq for training and evaluation."""

    def __init__(self,
                 env: VecEnv,
                 train_cfg,
                 log_dir=None,
                 device='cpu'):
        object.__init__(self)

        self.cfg=train_cfg
        self.alg_cfg = train_cfg["algorithm"]
        self.policy_cfg = train_cfg["policy"]
        self.device = device
        self.env = env

        # check if multi-gpu is enabled
        self._configure_multi_gpu()
        self.logger = Logger(
            log_dir=log_dir,
            cfg=self.cfg,
            env_cfg=self.env.cfg,
            num_envs=self.env.num_envs,
            is_distributed=self.is_distributed,
            gpu_world_size=self.gpu_world_size,
            gpu_global_rank=self.gpu_global_rank,
            device=self.device,
        )

        if self.env.num_privileged_obs is not None:
            num_critic_obs = self.env.num_privileged_obs
        else:
            num_critic_obs = self.env.num_observations['policy']
        cenet_in_dim = self.env.num_observations.get(
            "policy_hist",
            self.env.unwrapped.cfg.num_obs_hist * self.env.num_observations["policy"],
        )
        cenet_out_dim = 16 + self.env.cfg.n_state_est
        actor_critic_class = eval(self.policy_cfg.pop("class_name")) # ActorCritic
        policy: ActorCriticDreamWaq = actor_critic_class( self.env.num_observations['policy'],
                                                        num_critic_obs,
                                                        self.env.num_actions,
                                                        self.env.cfg.n_state_est,
                                                        cenet_in_dim,
                                                        cenet_out_dim,
                                                        **self.policy_cfg).to(self.device)
        alg_class = eval(self.alg_cfg.pop("class_name")) # PPODreamWaq
        self.alg: PPODreamWaq = alg_class(policy, device=self.device, **self.alg_cfg)
        
        # store training configuration
        self.num_steps_per_env = self.cfg["num_steps_per_env"]
        self.empirical_normalization = self.cfg["empirical_normalization"]
        self.experiment_name = self.cfg["experiment_name"]
        self.save_interval = self.cfg["save_interval"]
        self.save_best_after = self.cfg.get("save_best_after", self.save_interval)
        self.save_best_interval = self.cfg.get("save_best_interval", 0)
        self.save_best_epoch = 0

        # init storage and model
        self.alg.init_storage(self.env.num_envs, 
                              self.num_steps_per_env, 
                              self.env.num_observations,
                              self.env.num_actions
                              )

        # Decide whether to disable logging
        # We only log from the process with rank 0 (main process)
        self.disable_logs = self.is_distributed and self.gpu_global_rank != 0
        
        # Log
        self.log_dir = log_dir
        self.writer = None
        self.current_learning_iteration = 0

        _, _ = self.env.reset()
        print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!RESETRESETRESETRESETRESETRESETRESETRESETRESETRESETRESETRESETRESETRESETRESETRESETRESETRESETRESET!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
    
    def learn(self, num_learning_iterations, init_at_random_ep_len=False):
        self.logger.init_logging_writer()
        self.writer = self.logger.writer

        # randomize initial episode lengths (for exploration)
        if init_at_random_ep_len:
            self.env.episode_length_buf = torch.randint_like(
                self.env.episode_length_buf, high=int(self.env.max_episode_length)
            )

        obs_dict, extras = self.env.reset()
        obs_dict = {k: v.to(self.device) for k, v in obs_dict.items()}
        self.alg.policy.train() # switch to train mode (for dropout for example)

        # Book keeping
        ep_infos = []
        cur_score = best_score = -float('inf')
        rewbuffer = deque(maxlen=100)
        lenbuffer = deque(maxlen=100)
        cur_reward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
        cur_episode_length = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)

        start_iter = self.current_learning_iteration
        tot_iter = self.current_learning_iteration + num_learning_iterations
        for it in range(self.current_learning_iteration, tot_iter):
            start = time.time()
            # Rollout
            with torch.inference_mode():
                for i in range(self.num_steps_per_env):
                    # Sample actions
                    actions = self.alg.act(obs_dict)
                     # Step the environment
                    obs_dict, rewards, dones, extras = self.env.step(actions.to(self.env.device))
                    # Move to device
                    obs_dict = {k: v.to(self.device) for k, v in obs_dict.items()}
                    rewards, dones = rewards.to(self.device), dones.to(self.device)
                    self.alg.process_env_step(rewards, dones, extras, obs_dict)
                    self.logger.process_env_step(rewards, dones, extras)

                    if self.log_dir is not None:
                        # Book keeping
                        if 'episode' in extras:
                            ep_infos.append(extras['episode'])
                        elif "log" in extras:
                            ep_infos.append(extras["log"])
                        cur_reward_sum += rewards
                        cur_episode_length += 1
                        new_ids = (dones > 0).nonzero(as_tuple=False)
                        rewbuffer.extend(cur_reward_sum[new_ids][:, 0].cpu().numpy().tolist())
                        lenbuffer.extend(cur_episode_length[new_ids][:, 0].cpu().numpy().tolist())
                        cur_reward_sum[new_ids] = 0
                        cur_episode_length[new_ids] = 0

                stop = time.time()
                collection_time = stop - start

                # Learning step
                start = stop
                self.alg.compute_returns(obs_dict)
            
            # Update policy
            loss_dict = self.alg.update()

            stop = time.time()
            learn_time = stop - start
            self.current_learning_iteration = it
            
            # Logging info and save checkpoint
            if self.log_dir is not None and not self.disable_logs:
                # Log information
                self.logger.log(
                    it=it,
                    start_it=start_iter,
                    total_it=tot_iter,
                    collect_time=collection_time,
                    learn_time=learn_time,
                    loss_dict=loss_dict,
                    learning_rate=self.alg.learning_rate,
                    action_std=self.alg.policy.action_std,
                    rnd_weight=None,
                )
                # Save model
                if len(rewbuffer) > max(0.5 * rewbuffer.maxlen, 1):
                    cur_score = statistics.mean(rewbuffer)
                if it > self.save_best_after and it > self.save_best_epoch + self.save_best_interval and cur_score > best_score:
                    best_score = cur_score
                    self.save_best_epoch = it
                    self.save(os.path.join(self.log_dir, f"{self.experiment_name}.pt"),
                              infos={'score': best_score}, is_best=True)
                if it % self.save_interval == 0:
                    self.save(os.path.join(self.log_dir, f"model_{it}.pt"), infos={'score': cur_score})

            # Clear episode infos
            ep_infos.clear()

        # Save the final model after training
        if self.log_dir is not None and not self.disable_logs:
            self.save(os.path.join(self.log_dir, f"model_{self.current_learning_iteration}.pt"),
                      infos={'score': cur_score})
        self.logger.stop_logging_writer()

    def save(self, path, infos=None, is_best=False):
        torch.save({
            'model_state_dict': self.alg.policy.state_dict(),
            'optimizer_state_dict': self.alg.optimizer.state_dict(),
            'vae_optimizer_state_dict': self.alg.vae_optimizer.state_dict(),
            'iter': self.current_learning_iteration,
            'infos': infos,
            }, path)
        
        # Upload model to external logging service
        if is_best:
            self.logger.save_model(path, self.current_learning_iteration)

    def load(self, path: str, load_optimizer: bool = False, load_iteration: bool = False):
        loaded_dict = torch.load(path, weights_only=False, map_location=self.device)
        # -- Load model
        self.alg.policy.load_state_dict(loaded_dict["model_state_dict"], strict=False)
        # -- Load optimizer if used
        if load_optimizer:
            self.alg.optimizer.load_state_dict(loaded_dict["optimizer_state_dict"])
            if "vae_optimizer_state_dict" in loaded_dict:
                self.alg.vae_optimizer.load_state_dict(loaded_dict["vae_optimizer_state_dict"])
        # -- Load current learning iteration
        if load_iteration:
            self.current_learning_iteration = loaded_dict["iter"]
        return loaded_dict['infos']

    def get_inference_policy(self, device=None):
        self.alg.policy.eval() # switch to evaluation mode (dropout for example)
        if device is not None:
            self.alg.policy.to(device)
        return self.alg.policy.act_inference
