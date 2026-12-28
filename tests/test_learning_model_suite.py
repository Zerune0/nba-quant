import unittest
import numpy as np
from nba_learning_model_suite import markov, probabilities


class LearningModelTests(unittest.TestCase):
    def test_markov_uses_only_training_labels(self):
        x=np.array([[0.,1.],[0.,2.],[0.,3.],[0.,1.],[0.,2.],[0.,3.]])
        e=np.zeros((6,20,4)); y=np.array([1,1,1,0,0,0]); ids=np.array(['a']*3+['b']*3); lead=np.array([3,8,12,-3,-8,-12]); margin=np.zeros(6)
        train=(x,e,y,ids,lead,margin)
        p=markov(train,train,3,'game')
        altered=(x,e,1-y,ids,lead,margin)
        np.testing.assert_allclose(p,markov(train,altered,3,'game'))
        np.testing.assert_allclose(p.sum(1),1)

    def test_probabilities_normalized(self):
        p=probabilities(np.array([[0.,1.,0.],[.2,.3,.4]]))
        self.assertTrue((p>0).all())
        np.testing.assert_allclose(p.sum(1),1)
