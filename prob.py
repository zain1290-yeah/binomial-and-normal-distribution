import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import binom, norm

st.title("Binomial Distribution & Normal Approximation")

# User inputs
n = st.number_input("Number of trials (n)", min_value=1, value=10, step=1)
p = st.number_input("Probability of success (p)", min_value=0.0, max_value=1.0, value=0.5, step=0.01)

st.markdown("---")

st.header("Binomial Distribution")
x_vals = np.arange(0, n + 1)
binom_pmf = binom.pmf(x_vals, n, p)

# Plot Binomial PMF
fig, ax = plt.subplots()
ax.bar(x_vals, binom_pmf, color='skyblue', label='Binomial PMF')
ax.set_xlabel("Number of Successes")
ax.set_ylabel("Probability")
ax.set_title("Binomial Distribution PMF")
st.pyplot(fig)

# Optional: View probability of specific k
k = st.number_input("Compute P(X = k) from Binomial Distribution", min_value=0, max_value=int(n), step=1)
bin_prob = binom.pmf(k, n, p)
st.write(f"**P(X = {k}) = {bin_prob:.4f}**")

st.markdown("---")

# Normal Approximation
st.header("Normal Approximation")

mean = n * p
std = np.sqrt(n * p * (1 - p))

x_input = st.number_input("Value of x for normal approximation", value=int(mean), step=1)

# Continuity correction
x_low = x_input - 0.5
x_high = x_input + 0.5
norm_approx = norm.cdf(x_high, mean, std) - norm.cdf(x_low, mean, std)

st.write(f"**Normal Approximation (P({x_input - 0.5} < X < {x_input + 0.5})) = {norm_approx:.4f}**")

# Plot Normal Curve
x_range = np.linspace(0, n, 1000)
norm_pdf = norm.pdf(x_range, mean, std)

fig2, ax2 = plt.subplots()
ax2.plot(x_range, norm_pdf, label='Normal Approximation', color='orange')
ax2.bar(x_vals, binom_pmf, alpha=0.5, label='Binomial PMF', color='blue')
ax2.set_title("Binomial vs Normal Approximation")
ax2.legend()
st.pyplot(fig2)
