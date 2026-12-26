"""Energy models for hundreds of loosely linked variables, fitted by blocked Gibbs and closed-form updates."""
from .compile import Problem, compile_problem
from .solver import Fit, fit

__all__ = ["Fit", "Problem", "compile_problem", "fit"]
