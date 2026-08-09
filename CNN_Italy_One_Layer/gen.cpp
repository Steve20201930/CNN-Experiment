#include <iostream>
#include <random>
#include <fstream>
using namespace std;
int main()
{
    const int k = 10, kh = 3, kw = 3;
    const int mph = 4, mpw = 4;
    mt19937 generator;
    uniform_real_distribution<float> dist(-1.0, 1.0);
    ofstream file1("database_weight.txt");
    ofstream file2("database_kernel.txt");
    ofstream file3("database_bias.txt");
    for(int i = 0;i < k*mph*mpw*10;i++){
        file1 << dist(generator) << endl;
    }
    for(int i = 0;i < k*kh*kw;i++){
        file2 << dist(generator) << endl;
    }
    for(int i = 0;i < 10;i++){
        file3 << dist(generator) << endl;
    }
    return 0;
}