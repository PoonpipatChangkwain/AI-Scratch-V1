from scr.datasets.base import BaseDataset
import pandas as pd
import os
from sklearn.preprocessing import LabelEncoder
from scr.unitls.model_utils import TASK_TYPE
CAT_NAME = [
    'workclass',
    'education',
    'marital-status',
    'occupation',
    'relationship',
    'race',
    'gender'
]

NUM_NAME = [
    'fnlwgt',
    'educational-num',
]

class Adult(BaseDataset):
    '''
    Adult Dataset : https://www.kaggle.com/datasets/wenruliu/adult-income-dataset/data
        Adult Income Dataset
    Number of instances 48842
    Number of features 14

    Feature description

    age: continuous.
    workclass: Private, Self-emp-not-inc,
               Self-emp-inc, Federal-gov, Local-gov,
               State-gov, Without-pay, Never-worked.
    fnlwgt: continuous.
    education: Bachelors, Some-college, 11th, HS-grad,
               Prof-school, Assoc-acdm, Assoc-voc, 9th,
               7th-8th, 12th, Masters, 1st-4th, 10th,
               Doctorate, 5th-6th, Preschool.
    education-num: continuous.
    marital-status: Married-civ-spouse, Divorced, Never-married,
                    Separated, Widowed, Married-spouse-absent,
                    Married-AF-spouse.
    occupation: Tech-support, Craft-repair, Other-service, Sales,
                Exec-managerial, Prof-specialty, Handlers-cleaners,
                Machine-op-inspct, Adm-clerical, Farming-fishing,
                Transport-moving, Priv-house-serv, Protective-serv,
                Armed-Forces.
    relationship: Wife, Own-child, Husband, Not-in-family, Other-relative,
                  Unmarried.
    race: White, Asian-Pac-Islander, Amer-Indian-Eskimo, Other, Black.
    sex: Female, Male.
    capital-gain: continuous.
    capital-loss: continuous.
    hours-per-week: continuous.
    native-country: United-States, Cambodia, England, Puerto-Rico,
                    Canada, Germany, Outlying-US(Guam-USVI-etc), India,
                    Japan, Greece, South, China, Cuba, Iran, Honduras,
                    Philippines, Italy, Poland, Jamaica, Vietnam, Mexico,
                    Portugal, Ireland, France, Dominican-Republic, Laos,
                    Ecuador, Taiwan, Haiti, Columbia, Hungary, Guatemala,
                    Nicaragua, Scotland, Thailand, Yugoslavia, El-Salvador,
                    Trinadad&Tobago, Peru, Hong, Holand-Netherlands.
    '''
    def __init__(self,args):
        super(Adult, self).__init__(args)

        self.is_data_loaded = False
        self.tmp_file_names = ['adult.csv']
        self.name = 'adult'
        self.task_type = TASK_TYPE.BINARY_CLASS

    def load(self):
        path = os.path.join(self.data_path,self.tmp_file_names)
        df = pd.read_csv(path)