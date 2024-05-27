## Training performance

Training for each neural network is performed on a fixed testset with each implemented neural network potential. We repeat each training 5 times with random parameter initialization. 

### QM9

| NNP       | average number of epochs |time @ epoch [min:sec]| RMSE test set [kcal/mol]       | reported performance [kcal/mol |
|-----------|--------------------------|----------------------|--------------------------------|--------------------------------|
| ANI2x     |             400          |      0:10            |  0.7 +- 0.01                   |                                |
| SchNet    |             500          |      0:55            |  0.7 +- 0.02                   |       MAE: 0.322848            |
| PaiNN     |             300          |      1:10            |  0.6 +- 0.07                   |                                |
| PhysNet   |             106          |      1:00            |  10.7+- 5.32                   |                                |
| SAKE      |                          |                      |  1.1 +- 0.2                    |                                |
| TensorNet |                          |                      |                                |                                |
| SpookyNet |                          |                      |                                |                                |
