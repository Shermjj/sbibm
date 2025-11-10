from pathlib import Path
from typing import Callable, Optional

import pyro
import torch
from pyro import distributions as pdist

from sbibm.tasks.simulator import Simulator
from sbibm.tasks.task import Task


class GaussianLinear(Task):
    def __init__(
        self, dim: int = 10, prior_scale: float = 0.1, simulator_scale: float = 0.1
    ):
        """Gaussian Linear

        Inference of mean under Gaussian prior in 2D

        Args:
            dim: Dimensionality of parameters and data
            prior_scale: Standard deviation of prior
            simulator_scale: Standard deviation of noise in simulator
        """
        super().__init__(
            dim_parameters=dim,
            dim_data=dim,
            name=Path(__file__).parent.name,
            name_display="Gaussian Linear",
            num_observations=10,
            num_posterior_samples=10000,
            num_reference_posterior_samples=10000,
            num_simulations=[100, 1000, 10000, 100000, 1000000],
            path=Path(__file__).parent.absolute(),
        )

        self.prior_params = {
            "loc": torch.zeros((self.dim_parameters,)),
            "precision_matrix": torch.inverse(
                prior_scale * torch.eye(self.dim_parameters)
            ),
        }

        self.prior_dist = pdist.MultivariateNormal(**self.prior_params)
        self.prior_dist.set_default_validate_args(False)

        self.simulator_params = {
            "precision_matrix": torch.inverse(
                simulator_scale * torch.eye(self.dim_parameters),
            )
        }

    def get_prior(self) -> Callable:
        def prior(num_samples=1):
            return pyro.sample("parameters", self.prior_dist.expand_by([num_samples]))

        return prior

    def get_simulator(self, max_calls: Optional[int] = None, N: int = 1) -> Simulator:
        """Return a simulator that draws N i.i.d. observations per parameter."""
        precision = self.simulator_params["precision_matrix"]

        def simulator(parameters):
            # parameters: [dim] or [batch, dim]
            base = pdist.MultivariateNormal(
                loc=parameters,
                precision_matrix=precision,
            )
            # Expand to produce N i.i.d. samples along a new leading axis
            return pyro.sample("data", base.expand_by([N]))

        return Simulator(task=self, simulator=simulator, max_calls=max_calls)

    def _get_reference_posterior(
        self,
        num_observation: Optional[int] = None,
        observation: Optional[torch.Tensor] = None,
    ) -> pdist.Distribution:
        """Analytic Gaussian posterior for 1 or N i.i.d. observations.

        Args:
            num_observation: Index of the benchmark observation dataset.
            observation: Either a single vector of shape [dim] or a dataset
                of shape [N, dim] (N i.i.d. rows).

        Returns:
            MultivariateNormal posterior distribution.
        """
        assert not (num_observation is None and observation is None)
        assert not (num_observation is not None and observation is not None)

        if num_observation is not None:
            observation = self.get_observation(num_observation=num_observation)

        # observation: [dim] or [N, dim]
        # Reshape to [N, dim] (with N=1 if a single vector was given)
        Y = observation.reshape(-1, self.dim_data)
        N = Y.shape[0]
        y_sum = Y.sum(dim=0)  # [dim]

        Lambda0 = self.prior_params["precision_matrix"]          # [dim, dim]
        mu0 = self.prior_params["loc"]                           # [dim]
        Lambdax = self.simulator_params["precision_matrix"]      # [dim, dim]

        # Posterior precision and mean (solve instead of invert)
        Lambda_post = Lambda0 + N * Lambdax                      # [dim, dim]
        rhs = Lambda0 @ mu0 + Lambdax @ y_sum                    # [dim]
        mu_post = torch.linalg.solve(Lambda_post, rhs)           # [dim]

        posterior = pdist.MultivariateNormal(
            loc=mu_post,
            precision_matrix=Lambda_post,
        )
        return posterior


    def _sample_reference_posterior(
        self,
        num_samples: int,
        num_observation: Optional[int] = None,
        observation: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Sample reference posterior for given observation

        Uses closed form solution

        Args:
            num_samples: Number of samples to generate
            num_observation: Observation number
            observation: Instead of passing an observation number, an observation may be
                passed directly

        Returns:
            Samples from reference posterior
        """
        posterior = self._get_reference_posterior(
            num_observation=num_observation,
            observation=observation,
        )

        return posterior.sample((num_samples,))


if __name__ == "__main__":
    task = GaussianLinear()
    task._setup()
