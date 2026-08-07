# Stock Portfolio Optimization
<img width="50%" height="50%" src="plots/StockPrices.png">

## Introduction
This project attempts to find a mathematical solution on how to set a stock portfolio of $m$ stocks that optimizes the returns and minimizes the risk. By assuming that the change in stock prices can be modelled
as a Gaussian distribution, we can calculate the average return and variance (risk). To optimize the 
stock portfolio we optimize the share of stocks in the portfolio such that the returns are maximized
and the risk is minimized. In addition, we also want to include risk aversion parameter that can be manually set by the investor.


To maximize the returns and minimize the risk, we have used `scipy.optimize`'s [minimize function](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.minimize.html) in python. 

## Mathematical Theory of the Project

The weight of $m$ stocks is represented by the column vector $w \in \mathbb{R}^m$ and that prices of the stock 
over a period of time is $p \in \mathbb{R}^{(n+1) \times m}$. We have n+1 time-steps. $p_{j,i}$ represents the price of the $i$'th stock at time step $j$.


The fractional reward of stock is represented as the matrix $r \in \mathbb{R}^{n \times m}$. At time step $j$, the fractional reward of the $i$'th stock is calculated as 
```math
r_{i,j} = \frac{p_{j+1,i}-p_{j,i}}{p_{j,i}}.
```

Assuming that the fractional reward of a stock can be modelled as a Gaussian distribution, the means $\mu$ for each indivdual stock is calculated as 
```math
\mu_i = \frac{1}{n} \sum_j^n r_{i,j}.
```
The covariance matrix is calculated as
```math
\Sigma = \frac{1}{n}_1^{n} ((r_j - \mu)(r_j - \mu)^T).
```
To compute the return, we multiply the weights of the stocks with average returns. The risk is computed as the variance. 
```math
\mu_w = w^T \mu, \\
\sigma_w^2 = w^T \Sigma w.
```
Finally, to maximize the returns and minimize the variance, we can construct an equation that we want to maximize. Additionally, we also include a risk aversion parameter $\gamma > 0$.
```math
w^T \mu - \gamma w^T \Sigma w
```
that has the constraint $\sum_i^m w_i = 1$. 

## Code Example

To compute the maximization of the equation $w^T \mu - \gamma w^T \Sigma w$, we have to compute the $r$-matrix, $\mu$-matrix, $\Sigma$-matrix, and so on. For that end we have used a function programming approach where a function is reponsible to compute a single step. While writing the code it was important that it was readable and well-documented. As an example we therefore choose traditional for-loops over list comprehension. 

```Python
def r_matrix_maker(stock_matrix):
    """
    Calculates fractional reward of stocks

    Parameters
    ----------
    stock_matrix : numpy.ndarray
        (stock X day)-matrix of prices.

    Returns
    -------
    r_matrix : numpy.ndarray
        (stock X day-1)-matrix of fractional rewards calculated by using
        fractional_reward() iteratively.

    """
    list_of_r = []
    for stock in stock_matrix:
        r_stock = []
        for time_step in range(len(stock) - 1):
            r_j = fractional_reward(stock, time_step)
            r_stock.append(r_j)
        list_of_r.append(r_stock)
    r_matrix = np.array(list_of_r)
    return r_matrix
```

## Results
We have choosen five stocks for our portfolio. The five stocks are: *Kia*, *Hyundai Motor Company*, *Hanwha Life Insurance*, *Industrial Bank of Korea*, and *LG Electronics*. We have choosen to use the data of the stock prices from 1/1/2015 to 1/1/2023. To get the stock prices we imported the [Finance Data Reader API](https://github.com/FinanceData/FinanceDataReader). 


The final result, we get the stock portfolio weights for different risk aversion levels. It is clear from the table below that there is a significant difference in the invesment weights between $\gamma=1$ and $\gamma=2.8$.

| Stock Name               | Investment Weight ($\gamma = 1$) | Investment Weight ($\gamma = 1.6$) | Investment Weight ($\gamma = 2.2$) | Investment Weight ($\gamma = 2.8$) |
|:-------------------------|:--------------------------------:|:----------------------------------:|:----------------------------------:|:----------------------------------:|
| Kia                      | 0.51                             | 0.39                               | 0.34                               | 0.31                               |
| Hyundai Motor Company    | -0.06                            | -0.01                              | 0.01                               | 0.02                               |
| Hanwha Life Insurance    | -0.23                            | -0.13                              | -0.09                              | -0.06                              |
| Industrial Bank of Korea | 0.21                             | 0.33                               | 0.38                               | 0.41                               |
| *LG Electronics          | 0.57                             | 0.43                               | 0.36                               | 0.32                               |


When we plot the distributions for the probability for total rewards, we see for a higher risk aversion we get a smaller variance in total rewards (slimmer bell curve), and the probability for a higher total reward is much lower than when we have a lower risk aversion. In the case of a low risk aversion, we have a larger potential for bigger returns, however the curve is flatter meaning that the variance is greater, and the probability of getting a low total return is greater too. 


<img width="50%" height="50%" src="plots/RewardDistributionForDifferentGammas.png">


The <a href="ProjectReport.pdf">project report</a> provides a more in depth analysis of the results.  

## Shortcommings of the Mathematical Model
The main shortcomming of modelling the stock returns as a Gaussian distribution is that it does not include any mechanisms for human behavior or explanations of *why* the stock prices change. When comparing the model to empirical data, it is observed that the overall shape of change in stock prices is similar to a 
gaussian distributed. However, the tails of the empirrical data is fatter than those of the gaussian distribution. These tails are extreme events and has large impacts on the stock returns. These extreme events happen more often than what is predicted by the model.