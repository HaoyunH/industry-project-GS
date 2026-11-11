import numpy as np
import pytest
from powerforecast.shapley import exact_group_shap,permutation_group_shap

def test_exact_shapley_splits_interaction_credit_and_preserves_additivity():
    predict=lambda x:x[:,0]*x[:,1]+x[:,2]
    values,base,pred,_=exact_group_shap(predict,np.array([[2.,3.,5.]]),np.zeros((1,3)),[[0],[1],[2]])
    np.testing.assert_allclose(values[0,:,0],[3,3,5])
    np.testing.assert_allclose(base+values.sum(axis=1),pred)

def test_multioutput_grouped_shapley_and_permutation_linear_equivalence():
    predict=lambda x:np.column_stack([x[:,0]+2*x[:,1],3*x[:,0]-x[:,1]])
    cases=np.array([[2.,3.],[5.,7.]])
    background=np.array([[0.,0.],[1.,1.]])
    exact,base,pred,_=exact_group_shap(predict,cases,background,[[0],[1]])
    approximate,b2,p2,se=permutation_group_shap(predict,cases,background,[[0],[1]],permutations=8)
    np.testing.assert_allclose(exact,approximate)
    np.testing.assert_allclose(base,b2)
    np.testing.assert_allclose(pred,p2)
    np.testing.assert_allclose(se,0,atol=1e-7)

def test_overlapping_groups_rejected():
    with pytest.raises(ValueError,match="partition"):
        exact_group_shap(lambda x:x[:,0],np.ones((1,2)),np.zeros((1,2)),[[0],[0,1]])
