This page contains notes on protonation state sampling theory and algorithms for atomic potentials lacking explicit bonded terms

# Theory

Consider a system at equilibrium in a semigrand ensemble relevant for constant-pH simulation.

The **thermodynamic parameters** $\theta \equiv \{ \beta, p, \mu_H \}$ denote the external inverse thermal energy $\beta = (k_B T)^{-1}$, external pressure $p$, and external proton chemical potential $\mu_H$.

Denote the **instantaneous configuration** of the system by $x$, where the relevant scalar properties conjugate to the thermodynamic parameters are the potential energy $U(x)$, the instantaneous volume $V(x)$, and the instantaneous number of protons $N_H(x)$.

We can write the **reduced potential** $u(x; \theta)$ for this ensemble as

$$ u(x; \theta) = \beta U(x) + p V(x) + \mu_H N_H(x) $$

# Algorithms

# Useful experiments

