from abc import ABC, abstractmethod
import numpy as np
import pandas as pd


class Solver(ABC):
    """A solver. It may be initialized with some hyperparameters."""

    @abstractmethod
    def get_params(self):
        """Returns a dictionary of hyperparameters"""
        ...

    @abstractmethod
    def fit(self, X_train, y_train, *args, **kwargs):
        """
        A method that trains the model on given data.
        """
        ...

    @abstractmethod
    def predict(self, X_test):
        """
        A method that makes predictions on test data.
        """
        ...


class ID3Solver(Solver):

    def __init__(self, max_depth=None):
        self.max_depth = max_depth
        self.tree = None
        self.label_name = None

    def get_params(self):
        """Zwraca hiperparametry"""
        return {"max_depth": self.max_depth}

    def calc_total_entropy(self, train_data, label, class_list):
        """Oblicza całkowitą entropię zbioru danych"""
        total_row = train_data.shape[0]
        total_entr = 0

        for c in class_list:
            total_class_count = train_data[train_data[label] == c].shape[0]
            if total_class_count > 0:
                total_class_entr = - (total_class_count/total_row)*np.log2(total_class_count/total_row)
                total_entr += total_class_entr

        return total_entr

    def calc_entropy(self, feature_value_data, label, class_list):
        """Oblicza entropię dla konkretnej wartości cechy"""
        class_count = feature_value_data.shape[0]
        entropy = 0

        for c in class_list:
            label_class_count = feature_value_data[feature_value_data[label] == c].shape[0]

            entropy_class = 0
            if label_class_count != 0:
                probability_class = label_class_count/class_count
                entropy_class = - probability_class * np.log2(probability_class)

            entropy += entropy_class

        return entropy

    def calc_info_gain(self, feature_name, train_data, label, class_list):
        """Oblicza przyrost informacji dla danej cechy"""
        feature_value_list = train_data[feature_name].unique()
        total_row = train_data.shape[0]
        feature_info = 0.0

        for feature_value in feature_value_list:
            feature_value_data = train_data[train_data[feature_name] == feature_value]
            feature_value_count = feature_value_data.shape[0]
            feature_value_entropy = self.calc_entropy(feature_value_data, label, class_list)
            feature_value_probability = feature_value_count/total_row
            feature_info += feature_value_probability * feature_value_entropy

        return self.calc_total_entropy(train_data, label, class_list) - feature_info

    def find_most_informative_feature(self, train_data, label, class_list):
        """Znajduje cechę o największym przyroście informacji"""
        feature_list = train_data.columns.drop(label)
        max_info_gain = -1
        max_info_feature = None

        for feature in feature_list:
            feature_info_gain = self.calc_info_gain(feature, train_data, label, class_list)
            if max_info_gain < feature_info_gain:
                max_info_gain = feature_info_gain
                max_info_feature = feature

        return max_info_feature

    def generate_sub_tree(self, feature_name, train_data, label, class_list):
        """Generuje poddrzewo dla danej cechy"""
        feature_value_count_dict = train_data[feature_name].value_counts(sort=False)
        tree = {}

        for feature_value, count in feature_value_count_dict.items():
            feature_value_data = train_data[train_data[feature_name] == feature_value]

            assigned_to_node = False
            for c in class_list:
                class_count = feature_value_data[feature_value_data[label] == c].shape[0]

                if class_count == count:
                    tree[feature_value] = c
                    train_data = train_data[train_data[feature_name] != feature_value]
                    assigned_to_node = True
                    break
            if not assigned_to_node:
                tree[feature_value] = "?"

        return tree, train_data

    def make_tree(self, root, prev_feature_value, train_data, label, class_list, current_depth=0):
        # Warunek stopu: brak danych
        if train_data.shape[0] == 0:
            return

        # Warunek stopu: osiągnięto maksymalną głębokość
        if self.max_depth is not None and current_depth >= self.max_depth:
            # Przypisz najczęstszą klasę label to kolumna cardio
            most_common_class = train_data[label].mode()[0]
            if prev_feature_value != None:
                root[prev_feature_value] = most_common_class
            return

        # Warunek stopu: wszystkie przykłady należą do jednej klasy
        if len(train_data[label].unique()) == 1:
            class_value = train_data[label].iloc[0]
            if prev_feature_value != None:
                root[prev_feature_value] = class_value
            return

        max_info_feature = self.find_most_informative_feature(train_data, label, class_list)

        # Jeśli nie ma więcej cech do podziału
        if max_info_feature is None:
            most_common_class = train_data[label].mode()[0]
            if prev_feature_value != None:
                root[prev_feature_value] = most_common_class
            return

        tree, train_data = self.generate_sub_tree(max_info_feature, train_data, label, class_list)
        next_root = None

        if prev_feature_value != None:
            root[prev_feature_value] = dict()
            root[prev_feature_value][max_info_feature] = tree
            next_root = root[prev_feature_value][max_info_feature]
        else:
            root[max_info_feature] = tree
            next_root = root[max_info_feature]

        for node, branch in list(next_root.items()):
            if branch == "?":
                feature_value_data = train_data[train_data[max_info_feature] == node]
                self.make_tree(next_root, node, feature_value_data, label, class_list, current_depth + 1)

    def fit(self, X_train, y_train):

        # Łączenie X i y w jednosc
        train_data = X_train.copy()
        self.label_name = y_train.name if y_train.name else 'label'
        train_data[self.label_name] = y_train.values
        self.tree = {}

        # Pobranie listy klas czyli  0 i 1
        class_list = train_data[self.label_name].unique()
        self.make_tree(self.tree, None, train_data, self.label_name, class_list, current_depth=0)

        return self.tree

    def predict_single(self, tree, instance):
        """Predykcja dla pojedynczej instancji"""
        if not isinstance(tree, dict):
            return tree
        else:
            root_node = next(iter(tree))
            feature_value = instance[root_node]
            if feature_value in tree[root_node]:
                return self.predict_single(tree[root_node][feature_value], instance)
            else:
                # Jeśli wartość nie istnieje w drzewie, zwróć najczęstszą klasę
                return None

    def predict(self, X_test):
        if self.tree is None:
            raise ValueError("Model nie został wytrenowany. Użyj najpierw metody fit().")

        predictions = []
        for index, row in X_test.iterrows():
            pred = self.predict_single(self.tree, row)
            predictions.append(pred)

        return predictions

    def evaluate(self, X_test, y_test):
        predictions = self.predict(X_test)

        correct_count = 0
        for i in range(len(predictions)):
            if predictions[i] == y_test.iloc[i]:
                correct_count += 1

        accuracy = correct_count / len(y_test)
        return accuracy


# Przykład użycia:
if __name__ == "__main__":
    from sklearn.model_selection import train_test_split
    df = pd.read_csv("data/clean_data.csv", index_col=0)
    X = df[["age", "gender", "height", "weight", "ap_hi", 'ap_lo',
            'cholesterol', 'gluc', 'smoke', 'alco', 'active']]
    y = df["cardio"]

    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.15, random_state=27)
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.176, random_state=4)

    solver = ID3Solver(max_depth=2)
    tree = solver.fit(X_train, y_train)
    print(tree)
    print(f"Maksymalna głębokość: {solver.max_depth}")

    accuracy_val = solver.evaluate(X_val, y_val)
    print(f"Dokładność: {accuracy_val:.4f}")

    predictions = solver.predict(X_test)
    print(f"Przykładowe predykcje: {predictions[:10]}")



    # person = df.iloc[0]
    # person.loc["ap_hi"] = 3
    # person.loc["ap_li"] = 3
    # person2 = {'age': 0, 'gender': 2, 'height' : 1, 'weight': 0, 'ap_hi': 0, 'ap_lo': 0, 'cholesterol': 0, 'gluc': 0, 'smoke': 0, 'alco': 1, 'active': 1 }
    # person2 = pd.Series(person2)
    # print(solver.predict_single(tree, person))
    # print(solver.predict_single(tree, person2))


