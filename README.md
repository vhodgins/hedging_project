## Hedging Project 
# Author - Vincent Hodgins


Run with uv run main.py

Or use the uv .venv within main.ipynb

Answers this assignment 
![alt text](image.png)

But goes a little more in depth. Uses an engine where one can add any number of options with 
different parameters to achieve a net position. Then see its performance in the context 
of a supplied stock (or theoretically, could group together sims for a portfolio simulation).

Finally a VaR can be computed, either delta normal (linear approximation) or with monte carlo. 


Some notes : 

- days in year convention: I still could probably use guidance on the best choice here, 
  but in this problem I decided to use 365.25 as days in year so that weekends work properly. 

  This made the VaR horizon kind of funny.. so I maps bdays to an annual schedule. 

- option expiration : currently, the sim does not account for adding cash / stock received on
  expiration. Could be added. but in the interest of time I omitted, since the option in the 
  example expires long after the data ends. Instead it just zeros all greeks.

- testing : again, in the interest of time, a rigorous testing piece was not added. Validation
  mostly came from my looking at results visually and saying - yeah these make sense. For example
  delta near abs(1) when deep in the money, theta spiking near expiration for out of money options. 
