# -*- coding: utf-8 -*-
"""
Created on Thu May 11 10:32:03 2023

@author: Frej
"""

# Packages used in the code
import pandas_datareader as pdr
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm
from datetime import datetime
from scipy.optimize import minimize, Bounds
# ------------------------------------------------------


"""
Part 1) of the Assigment
"""


def filter_data(data):
    """
    Filters NaN-values out of a given dataset

    Parameters
    ----------
    data : np.ndarray
        1d Numpy array with potential NaN-values.

    Returns
    -------
    data : np.ndarray
        1d Numpy array of data with all NaN-values replaced by
        interpolated values, using numpy.interp.

    """

    # Citation for code below in function to filter data
    # https://stackoverflow.com/questions/9537543/replace-nans-in-numpy-array
    # -with-closest-non-nan-value

    mask = np.isnan(data)
    data[mask] = np.interp(np.flatnonzero(
        mask), np.flatnonzero(~mask), data[~mask])
    return data


def get_price(stocks, step_size, start_date, end_date):
    """
    Retrieves and reformats opening price data from korean stock market

    Parameters
    ----------
    stocks : List
        List of strings of naver-indexed stocks.
    step_size : Int
        Integer describing fraction of days in naver data to return.
    start_date : String
        Starting date for stock data in format 'Y-m-d'.
    end_date : String
        Ending date for stock data format 'Y-m-d'.

    Returns
    -------
    stock_matrix_filtered : numpy.ndarray
        (stock X day)-matrix of opening prices every step_size days between
        start_date and end_date, found by requesting data from naver API,
        by using pandas_datareader.DataReader.
    stock_dates : pandas.core.series.Series
        Pandas dataframe containing series of dates where opening price was
        sampled.
    """

    if not isinstance(step_size, int):
        raise TypeError(f'step_size should be int, not {type(step_size)}')

    try:
        start = datetime.strptime(start_date, '%Y-%m-%d')
        end = datetime.strptime(end_date, '%Y-%m-%d')
        if start > end:
            raise ValueError('End date is earlier than Start date')
    except ValueError:
        print('Invalid date-strings, dates should be in the format y-m-d')

    # Gathers list of dataframes from Korean stock market API
    stock_dataframes = [
        pdr.DataReader(
            stock,
            'naver',
            start=start_date,
            end=end_date)['Open'] for stock in stocks]

    # Converts opening prices to floats in numpy array matrix
    stock_matrix = [pd.to_numeric(row, downcast='float')
                    for row in stock_dataframes]

    # Filters result to match step_size
    stock_matrix_steps = np.array(
        [row.iloc[::step_size] for row in stock_matrix])

    stock_matrix_filtered = [filter_data(stock)
                             for stock in stock_matrix_steps]

    # Finds the time data and collects it as a 1d dataframe, then filters it
    # to match step_size
    stock_dates = stock_dataframes[0].reset_index()['Date'][::step_size]

    return stock_matrix_filtered, stock_dates


def plot_price(stocks_matrix, dates, stock_names):
    """


    Parameters
    ----------
    stocks_matrix : numpy.ndarray
        (stock X day)-matrix of opening prices.
    dates : List
        .
    stock_names : pandas.core.series.Series
        Pandas dataframe containing series of dates where opening price was
        sampled.

    Returns
    -------
    None.

    """

    for stock, stock_name in zip(stocks_matrix, stock_names):
        plt.plot(dates, stock, label=stock_name)

    plt.xlabel('Dates')
    plt.ylabel('Price [unit]')
    plt.title('Stock Prices', fontsize=16)
    plt.legend(bbox_to_anchor=(0, 1), loc="lower right")
    plt.tight_layout()
    plt.show()


"""
Part 2) of the Assignment
"""


def fractional_reward(price_list, index):
    """
    Calculates fractional reward at given index of a list

    Parameters
    ----------
    price_list : List
        One-dimensional list of changing price-floats. Assumes x[0] is non-zero
    index : Int
        Index of the price_array where fractional reward will be calculated.

    Returns
    -------
    f_reward : float
        fractional reward float calculated by using (x[i]-x[i+1])/x[i].
        In the case where x[i]=0. , edits x[i] in list to be x[i-1] and calls
        function recursively until result is found.
    """
    try:
        f_reward = (price_list[index + 1] -
                    price_list[index]) / price_list[index]
        return f_reward
    except ZeroDivisionError:
        price_list[index] = price_list[index - 1]
        return fractional_reward(price_list, index)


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


def u_matrix_maker(r_matrix):
    """
    Calculates the means of fractional rewards of stocks

    Parameters
    ----------
    r_matrix : numpy.ndarray
        (stock X day-1)-matrix of fractional rewards.

    Returns
    -------
    u_matrix : numpy.ndarray
        (stock X 1)-column vector of mean stock fractional price.

    """
    n = len(r_matrix[0]) + 1
    u_matrix = np.array([1 / n * r_matrix.sum(axis=1)]).T
    return u_matrix


def covariance_matrix_maker(r_matrix, u_matrix):
    """
    Constructs a covariance matrix from a given mean and fractional reward

    Parameters
    ----------
    r_matrix : numpy.ndarray
        (stock X day-1)-matrix of fractional rewards.
    u_matrix : numpy.ndarray
        (stock x 1)-column vector of mean stock fractional price.

    Returns
    -------
    covariance_matrix : numpy.ndarray
        (stock X stock)-Covariance matrix calculated by using (X-µ)(X-µ)'/n.

    """
    n = len(r_matrix[0]) + 1
    column_r_minus_mu = r_matrix - u_matrix
    covariance_matrix = 1 / n * np.dot(column_r_minus_mu, column_r_minus_mu.T)
    return covariance_matrix


def variance(covariance_matrix):
    """
    Simple variance calculator from given covariance

    Parameters
    ----------
    covariance_matrix : numpy.ndarray
        (stock X stock)-Covariance matrix

    Returns
    -------
    var : numpy.ndarray
        (1 X stock)-vector of the variances found at the diagonals of
        covariance_matrix

    """
    var = np.sqrt(np.diag(covariance_matrix))
    return var


def func_to_maximize(portfolio, u_matrix, gamma, covariance_matrix):
    """
    Calculates expected reward from a given investment portfolio

    Parameters
    ----------
    portfolio : np.ndarray
        Column vector describing percentage of cash to invest,
        or short in a particular stock.
    u_matrix : np.ndarray
        (stock x 1)-column vector of mean stock fractional price.
    gamma : float
        number representing willingness to take risks on investments
    covariance_matrix : np.ndarray
        (stock X stock)-Covariance matrix

    Returns
    -------
    investment_value : float
        Number representing the gain or loss of a particular investment,
        calculated using pµ - γpΣp'.

    """

    investment_value = - (np.dot(portfolio.T,
                                 u_matrix) - np.dot(np.dot(portfolio.T,
                                                           covariance_matrix),
                                                    portfolio) * gamma)[0]
    return investment_value


def maximize_portfolio(u_matrix, gamma, covariance_matrix):
    """
    Maximizes reward from investment in individual stocks

    Parameters
    ----------
    u_matrix : numpy.ndarray
        (stock x 1)-column vector of mean stock fractional price.
    gamma : float
        Input value determining risk aversion
    covariance_matrix : numpy.ndarray
        (stock X stock)-Covariance matrix

    Returns
    -------
    optimal_portfolio : scipy.optimize.optimize.OptimizeResult
        Contains maximization process data alongside the found
        portfolio vector "x" if terminated successfully

    """
    starting_guess = u_matrix
    bounds = Bounds(-1, 1)
    opt_constraints = ({'type': 'eq',
                        'fun': lambda W: 1.0 - np.sum(W)})

    optimal_portfolio = minimize(func_to_maximize,
                                 starting_guess,
                                 args=(u_matrix,
                                       gamma,
                                       covariance_matrix),
                                 tol=10**(-13),
                                 method='SLSQP',
                                 bounds=bounds,
                                 constraints=opt_constraints)

    return optimal_portfolio


# plotting all the stock prices
def gaussian_plotter(r_matrix, u_matrix, sigma, stock_names):
    """
    Plots the deviation of fractional rewards of individual stocks

    Parameters
    ----------
    r_matrix : numpy.ndarray
        (stock X day-1)-matrix of fractional rewards.
    u_matrix : numpy.ndarray
        (stock x 1)-column vector of mean stock fractional price.
    sigma : numpy.ndarray
        (1 X stock)-array of variances.
    stock_names : list
        (1 X stock)-array of displayed names

    Returns
    -------
    None.

    """

    # Help to plot histograms
    # https://stackoverflow.com/questions/20174468/how-to-create-subplots-of-
    # pictures-made-with-the-hist-function-in-matplotlib-p?fbclid
    # =IwAR1lpz1h55tIHrf-nXEpf4zlMjvJ2JOZDEv0JAfsAhV4X-XZ8H6i_rrDmnw

    fig, ax_histograms = plt.subplots(len(stocks), sharex=True, figsize=(8, 8))

    fig.supxlabel('Fractional reward')
    fig.supylabel('Frequency, [Density]')

    for index, ax in enumerate(ax_histograms.ravel()):

        xmin = norm.ppf(0.01, loc=u_matrix[index][0], scale=sigma[index])
        xmax = norm.ppf(0.99, loc=u_matrix[index][0], scale=sigma[index])
        xs = np.linspace(xmin, xmax, 100)

        gaussian_curve = norm.pdf(
            xs, loc=u_matrix[index][0], scale=sigma[index])

        ax.hist(
            r_matrix[index],
            density=True,
            bins=20,
            range=[
                xmin,
                xmax],
            edgecolor='black',
            label=stock_names[index])
        ax.plot(
            xs,
            gaussian_curve,
            label=f'µ={u_matrix[index][0]:.2E}, σ={sigma[index]:.2E}')
        ax.legend()
    plt.suptitle('Distribution of Fractional Reward', fontsize=16)
    plt.tight_layout()
    plt.show()
    return


def scatter_plot(portfolio_matrix, gammas, stock_names):
    """


    Parameters
    ----------
    portfolio_matrix : numpy.ndarray
        DESCRIPTION.
    gammas : TYPE
        DESCRIPTION.
    stock_names : TYPE
        DESCRIPTION.

    Returns
    -------
    None.

    """

    for w, stock_name in zip(portfolio_matrix, stock_names):
        plt.scatter(gammas, w, label=stock_name)

    plt.title('Change of investment as change of risk', fontsize=16)
    plt.xlabel(r'Aversion risk parameter, $\gamma$')
    plt.ylabel('Investment share, w')

    plt.legend(bbox_to_anchor=(0, 1), loc="lower right")
    plt.show()

    return


# Input data
stocks = ['000270', '005380', '088350', '024110',
          '066570']  # The stocks we want to analyze


stock_names = ['Kia', 'Hyundai Motor Company', 'Hanwha Life Insurance',
               'Industrial Bank of Korea', 'LG Electronics']

period = ('2015-01-01', '2023-01-01')  # The period of our stocks

step_size = 2  # The time step size

gammas = (np.arange(10) / 5) + 1  # Risk aversions


# Using functions described above to produce data
stocks_matrix, dates = get_price(stocks, step_size, period[0], period[1])


plot_price(stocks_matrix, dates, stock_names)


r_matrix = r_matrix_maker(stocks_matrix)

u_matrix = u_matrix_maker(r_matrix)

covariance_matrix = covariance_matrix_maker(r_matrix, u_matrix)

sigma = variance(covariance_matrix)

gaussian_plotter(r_matrix, u_matrix, sigma, stock_names)


portfolio_list = np.array([maximize_portfolio(
    u_matrix, gamma, covariance_matrix).x for gamma in gammas]).T
scatter_plot(portfolio_list, gammas, stock_names)

print(maximize_portfolio(u_matrix, gammas[0], covariance_matrix))

# calculating stock portfolio vectors
for gamma in gammas:
    #    # http://cissandbox.bentley.edu/sandbox/wp-content/uploads/2022-02-10
    #      -Documentation-on-f-strings-Updated.pdf
    portfolio_list = maximize_portfolio(u_matrix, gamma, covariance_matrix).x
    print(f'\n For {gamma=}, invest as following:')
    str_stock = 'Stock'
    str_investment = 'Investment'
    print(f'{str_stock:>25} {str_investment:>15}')
    for stock, stock_name in zip(portfolio_list, stock_names):
        print(f'{stock_name:>24}: {stock:>15.2f}')
