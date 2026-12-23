import random
import numpy as np


popSize = 500 # جمعیت اولیه
maxGeneration = 1500 # تعداد تکرار نسل
pc = 0.95 # نرخ crossovedr
pm = 0.15 # نرخ mutation
maxGen = 15 # تعداد ویژگیها

minX = -10 # محدوده جواب - min
maxX = 10 # محدوده جواب - max


def initPopulation(popSize, maxGen):
    '''
    Initialize the population
    :param popSize: تعداد جمعیت
    :param maxGen: تعداد ویژگی
    :return: جمعیت اولیه در قالب numpy
    '''
    population = np.zeros((popSize, maxGen))
    for pop in range(popSize):
        for gen in range(maxGen):
            population[pop, gen] = random.uniform(minX, maxX)

    return population

def crossover(population):
    # انتخاب والدین
    # به هم زدن لیست والدین
    # عملیات crossover
    # برگرداندن لیست فرزندان

    parents = []
    for pop in population:
        r = random.random()
        if r <= pc:
            parents.append(pop)
    parents = np.array(parents)
    np.random.shuffle(parents)

    parents = np.asarray(parents).reshape(-1, population.shape[1])

    childs = []
    for i in range(0, len(parents) - 1, 2):
        p1 = parents[i]
        p2 = parents[i+1]

        cutPoint = random.randint(1, maxGen-2)
        c1 = np.append(p1[:cutPoint] , p2[cutPoint:])
        c2 = np.append(p2[:cutPoint] , p1[cutPoint:])

        childs.append(c1)
        childs.append(c2)

    childs = np.asarray(childs).reshape(-1, population.shape[1])

    return childs


def mutation(childs):
    # انتخاب فرزند
    # انتخاب ویژگی
    # تغییر مقدار ویژگی
    mutants = []
    for child in childs:
        r = random.random()
        if r <= pm:
            newChild = child.copy()
            gen = random.randint(0, maxGen-1)
            newChild[gen] = random.uniform(minX, maxX)
            mutants.append(newChild)

    return mutants


def selection(population, childs, mutants):
    totalPop = np.append(population, childs, axis=0)
    if len(mutants) > 0:
        totalPop = np.append(totalPop, mutants, axis=0)
    totalPop = sorted(totalPop, key=lambda x:fitness(x))

    return totalPop[:popSize]


def fitness(pop):
    # min
    # sum(x[i] ^ 2)    i: 0 --> len(pop)-1
    s = 0
    for i in range(len(pop)):
        s += pop[i] ** 2

    return s


if __name__ == '__main__':
    population = initPopulation(popSize, maxGen)

    for generation in range(maxGeneration):
        print(f'Generation : {generation} -- '
              f'Fitness: {fitness(population[0])}')
        childs = crossover(population)
        mutants = mutation(childs)
        population = selection(population, childs, mutants)

    answer = population[0]
    bestfitness = fitness(answer)
    print(f'answer is : \n{answer} -- Best Fitness: {bestfitness}')
