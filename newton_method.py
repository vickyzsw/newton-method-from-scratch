# step 1: 1st drivative

def derivative(f, x, h = 1e-5): # moved h and convert the number to scientific notation.
    return (f(x + h) - f(x - h)) / 2 * h #use central-difference method

# second derivative

def second_derivative(f, x, h = 1e-5):
    return (derivative(f, x + h) - derivative(f, x)) / h

# step 3: next x value define

def newton_self(f, x_0):
# def a function 让我们可以自由地选择starting value.
    x_t = x_0
    x_new = x_t - derivative(f, x_t) / second_derivative(f, x_t)

# step 4: while loop
    while abs(x_new - x_t)>0.00001:
        x_t =x_new
        x_new = x_t - derivative(f, x_t) / second_derivative(f, x_t)
    return x_new
    
     
    