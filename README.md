name: Norman Sackett

email: nsackett@u.rochester.edu


This project contains the a7a TEST and TRAIN files as well as a stochastic logistic regression training model. The program should be run with:

python logistic.py --lr [learning rate] --iterations [# of iterations] a7a.train a7a.test

(these are the only train and test files, but any other libsvm files would work)


After all iterations are complete, the program will display a plot of test accuracy over iterations with matplotlib. In my testing, I found that a lower learning rate (~0.001) will give a lower initial loss and slower but longer-lasting progress toward higher accuracy. A larger learning rate (~0.1) will give lower initial accuracy and will change in its accuracy by large amounts, but will quickly settle and stay constant. Smaller learning rates therefore benefit much more from more iterations than larger learning rates do. In addition, smaller learning rates will often have a better accuracy, though not always for a very small learning rate and a low number of iterations.
