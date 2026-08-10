#include <iostream>
#include <random>
#include <fstream>
#include <cmath>
using namespace std;
int main()
{
    const int layers = 4;
    const int k = 16, kh = 4, kw = 4;
    const int mph = 4, mpw = 4;

    random_device rd;
    mt19937 generator(rd());
    normal_distribution<float> distl0(0.0f, sqrt(2.0f / (kh * kw)));
    normal_distribution<float> distln(0.0f, sqrt(2.0f / (k * kh * kw)));
    normal_distribution<float> distfc(0.0f, sqrt(2.0f / (k * mph * mpw)));

    ofstream file1("database_weight.txt");
    ofstream file2("database_kernel.txt");
    ofstream file3("database_bias.txt");
    for(int i = 0;i < k*mph*mpw*10;i++){
        file1 << distfc(generator) << endl;
    }
    for(int i = 0;i < layers*k*k*kh*kw;i++){
        int l = i / (k*k*kh*kw);
        if(l == 0){
            if(i < k*kh*kw) file2 << distl0(generator) <<endl;
            else file2 << 0.0f <<endl;
        }else{
            file2 << distln(generator) <<endl;
        }
    }
    for(int i = 0;i < 10;i++){
        file3 << "0.0" << endl;
    }
    return 0;
}