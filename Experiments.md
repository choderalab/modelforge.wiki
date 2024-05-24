## Training performance

Training for each neural network is performed on a fixed testset with each implemented neural network potential. We repeat each training 5 times with random parameter initialization. 

### QM9

| NNP       | average number of epochs |time @ epoch [min:sec]| RMSE test set [kcal/mol]       | reported performance [kcal/mol |
|-----------|--------------------------|----------------------|--------------------------------|--------------------------------|
| ANI2x     |             282          |      0:10            |                                |                                |
| SchNet    |             500          |      0:55            |  0.9 +-                        |       MAE: 0.322848
| PaiNN     |             300          |      1:10            |  0.6                           |                                |
| PhysNet   |                          |      1:00            |                                |                                |
| SAKE      |                          |                      |                                |                                |
| TensorNet |                          |                      |                                |                                |
| MACE      |                          |                      |                                |                                |
| SpookyNet |                          |                      |                                |                                |
