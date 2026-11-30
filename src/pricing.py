import numpy as np
from scipy.stats import norm

def black_scholes(S, K, T, r, q, sigma):
    S, K, T, r, q, sigma = (np.asarray(x, dtype=float)
        for x in (S, K, T, r, q, sigma))

    if np.any(S <= 0) or np.any(K <= 0):
        raise ValueError("Index level and strike must be positive.")

    if np.any(T <= 0) or np.any(sigma <= 0):
        raise ValueError("Time and volatility must be positive.")

    # Generalized BSM 
    # Lecture 16, Slide 3
    F = S * np.exp((r - q) * T)

    d1 = (np.log(F / K) + 0.5 * sigma**2 * T) / (sigma * np.sqrt(T))

    d2 = d1 - sigma * np.sqrt(T)

    c = np.exp(-r * T) * (F * norm.cdf(d1) - K * norm.cdf(d2))

    p = np.exp(-r * T) * (K * norm.cdf(-d2) - F * norm.cdf(-d1))

    if c.ndim == 0:
        return float(c), float(p)

    return c, p


def straddle_price(S, K, T, r, q, sigma):

    call, put = black_scholes(S, K, T, r, q, sigma)

    return call + put


if __name__ == "__main__":

    call, put = black_scholes(S=100, K=100, T=30 / 365, r=0.04, q=0.02, sigma=0.20)

    print(f"Call: {call:.4f}")
    print(f"Put: {put:.4f}")
    print(f"Straddle: {call + put:.4f}")