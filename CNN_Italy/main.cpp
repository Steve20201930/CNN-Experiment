#include <iostream>
#include <fstream>
#include <random>
#include <unistd.h>
using namespace std;

const int h = 10, w = 10;
const int k = 10, kh = 3, kw = 3;
const int mph = 4, mpw = 4; //The value must be checked manually by controller
bool manual = false; //Switch controller
int num = 200;

void input(int (&origin)[h][w]){
    for(int i = 0;i < h;i++){
        for(int j = 0;j < w;j++){
            cin >> origin[i][j];
        }
    }
}

void auto_input(int (&origin)[h][w], int n, int m){
    ifstream file("MNIST.txt");
    
    int ptr[h*w*num*10];

    int index = 0;
    int value;

    while(file >> value){
        if(index == num*100*10){
            break;
        }
        ptr[index] = value;
        index++;
    }

    int start = (n*num + m)*100;

    for(int i = 0;i < h;i++){
        for(int j = 0;j < w;j++){
            origin[i][j] = ptr[start + i*w + j];
        }
    }
}

float ReLU(float x){
    return x > 0 ? x : 0.0f;
}

void convlize(int (&origin)[h][w], float (&kernel)[kh][kw], float (&conv)[h-kh+1][w-kw+1], float (&relued)[h-kh+1][w-kw+1]){
    for(int i = 0;i < h-kh+1;i++){
        for(int j = 0;j < w-kw+1;j++){
            float current=0;

            for(int y = 0;y < kh;y++){
                for(int x = 0;x < kw; x++){
                    current = current + kernel[y][x]*origin[i+y][j+x];
                }
            }
            conv[i][j]=current;
            relued[i][j]=ReLU(current);
        }
    }
}
void maxpoolize_backward(float (&grad_relued)[h-kh+1][w-kw+1], float (&grad_maxpool)[mph][mpw], bool (&maxpool_mask)[h-kh+1][w-kw+1]){
    int skip_h = (h-kh+1) / mph, skip_w = (w-kw+1) / mpw;
    for(int i = 0;i < mph;i++){
        for(int j = 0;j < mpw;j++){
            for(int y = 0;y < skip_h;y++){
                for(int x = 0;x < skip_w;x++){
                    if (maxpool_mask[i * skip_h + y][j * skip_w + x] == true){
                        grad_relued[i * skip_h + y][j * skip_w + x] = grad_maxpool[i][j];
                    }
                }
            }
        }
    }
}
void maxpoolize(float (&relued)[h-kh+1][w-kw+1], float (&maxpool)[mph][mpw], bool (&maxpool_mask)[h-kh+1][w-kw+1]){
    int skip_h = (h-kh+1) / mph, skip_w = (w-kw+1) / mpw;
    for(int i = 0;i < mph;i++){
        for(int j = 0;j < mpw;j++){
            float current= -1e9;
            int max_x = 0, max_y = 0;

            for(int y = 0;y < skip_h;y++){
                for(int x = 0;x < skip_w;x++){
                    maxpool_mask[i * skip_h + y][j * skip_w + x] = false;
                    
                    if (relued[i * skip_h + y][j * skip_w + x] >= current){
                        max_x = j * skip_w + x;
                        max_y = i * skip_h + y;
                    }
                    current = max(current,relued[i * skip_h + y][j * skip_w + x]);
                }
            }
            maxpool_mask[max_y][max_x] = true;
            maxpool[i][j] = current;
        }
    }
}
void softmaxlize(float (&fc)[10], float (&res)[10]){
    float maxv = fc[0];
    for(int i = 0;i < 10;i++){
        maxv = max(maxv, fc[i]);
    }

    float deno = 0;
    for(int i = 0;i < 10;i++){
        deno += exp(fc[i] - maxv);
    }

    for(int i = 0;i < 10;i++){
        res[i] = exp(fc[i] - maxv) / deno;
    }
}
void read(float (&kernels)[k][kh][kw], float (&weight)[10][k*mph*mpw], float (&bias)[10]){
    ifstream file1("database_kernel.txt");
    ifstream file2("database_weight.txt");
    ifstream file3("database_bias.txt");
    string get = "";
    float *ptr1 = &kernels[0][0][0];
    float *ptr2 = &weight[0][0];
    float *ptr3 = &bias[0];
    long a1 = 0;
    long a2 = 0;
    long a3 = 0;
    while(getline(file1,get) && a1 < k*kh*kw){
        ptr1[a1] = stof(get);
        a1++;
    }
    while(getline(file2,get) && a2 < 10*k*mph*mpw){
        ptr2[a2] = stof(get);
        a2++;
    }
    while(getline(file3,get) && a3 < 10){
        ptr3[a3] = stof(get);
        a3++;
    }
    file1.close();
    file2.close();
    file3.close();
}
void save(float (&kernels)[k][kh][kw], float (&weight)[10][k*mph*mpw], float (&bias)[10]){
    ofstream file1("database_kernel.txt");
    ofstream file2("database_weight.txt");
    ofstream file3("database_bias.txt");
    float *ptr1 = &kernels[0][0][0];
    float *ptr2 = &weight[0][0];
    float *ptr3 = &bias[0];

    for(int i = 0;i < k*kh*kw;i++){
        file1 << ptr1[i] <<endl;
    }
    for(int i = 0;i < 10*k*mph*mpw;i++){
        file2 << ptr2[i] <<endl;
    }
    for(int i = 0;i < 10;i++){
        file3 << ptr3[i] <<endl;
    }
    file1.close();
    file2.close();
    file3.close();
}
void save_record(int correct, int record){
    ofstream file4("Record.txt", ios::app);
    file4 << to_string(float(correct)/float(record)) <<endl;
    file4.close();
}
void softmaxlize_backward(float (&res)[10], int ans, float (&grad_fc)[10]){
    for(int i = 0;i < 10;i++){
        grad_fc[i] = res[i];
    }

    grad_fc[ans] = grad_fc[ans] - 1;
}
void relu_backward(float (&conv)[h-kh+1][w-kw+1], float (&grad_relued)[h-kh+1][w-kw+1], float(&grad_conv)[h-kh+1][w-kw+1]){
    for(int i = 0;i < h-kh+1;i++){
        for(int j = 0;j < w-kw+1;j++){
            if(conv[i][j]>0){
                grad_conv[i][j] = grad_relued[i][j];
            }else{
                grad_conv[i][j] = 0;
            }
        }
    }
}
int main()
{
    int epoch = 60000;
    int record = 500;
    int correct = 0;
    int r = 0;
    mt19937 gen;
    uniform_int_distribution<int> ngen(0, 9);
    // uniform_int_distribution<int> mgen(0, num-1);
    
    for(int e = 1;e <= epoch;e++){
        r++;
        if (r == record){
            save_record(correct, record);
            correct = 0;
            r = 0;
        }
        int origin[h][w];
        int ans = 0;
        float kernels[k][kh][kw];
        float conved[k][h-kh+1][w-kw+1];
        float relued[k][h-kh+1][w-kw+1];
        float maxpool[k][mph][mpw];
        bool maxpool_mask[k][h-kh+1][w-kw+1];
        float flatten[k*mph*mpw];
        float weight[10][k*mph*mpw];
        float fc[10];
        float res[10];
        float bias[10];
        float loss;
        /*Input*/
        int m = (rand()%(num-0)) + 0;
        if(manual){
            input(origin);
        }else{
            ans = ngen(gen);
            auto_input(origin, ans, m);
        }

        read(kernels, weight, bias);
        /*CONV+ReLU*/
        for(int i = 0;i < k;i++){
            convlize(origin, kernels[i], conved[i], relued[i]);
        }
        /*Max Pooling*/
        for(int i = 0;i < k;i++){
            maxpoolize(relued[i], maxpool[i], maxpool_mask[i]);
        }
        /*Flatten*/
        long n = 0;
        for(int a = 0;a < k;a++){
            for(int i = 0;i < mph;i++){
                for(int j = 0;j < mpw;j++){
                    flatten[n] = maxpool[a][i][j];
                    n++;
                }
            }
        }
        /*Fully Connected*/
        for(int a = 0;a < 10;a++){
            fc[a] = 0.0f;
            for(int b = 0;b < k*mph*mpw;b++){
                fc[a] = fc[a] + weight[a][b] * flatten[b];
            }
            fc[a] += bias[a];
        }
        /*Softmax*/
        softmaxlize(fc,res);

        /*Output*/  
        float result = res[0];
        int final = 0;
        cout << setiosflags(ios::fixed);
        for(int a = 0;a < 10;a++){
            cout << a << ':' << setprecision(6) << res[a] <<endl;
            if(res[a] > result){
                final = a;
                result = res[a];
            }
        }
        cout << '[' << final << ']'<<endl;
        /*Recording*/
        if(final == ans && !manual){
            correct++;
        }
        if(manual){
            cin >> ans;
        }

        /*Loss*/
        loss = -log(res[ans]);

        cout << "LOSS: " << loss << "][Epoch: "<< e << "/" << epoch << endl;

        /*      Backward        */

        /*Softmax backward*/
        float grad_fc[10];
        softmaxlize_backward(res, ans, grad_fc);
        /*Weight backward*/
        float grad_weight[10][k*mph*mpw];
        for(int a = 0;a < 10;a++){
            for(int b = 0;b < k*mph*mpw;b++){
                grad_weight[a][b] = grad_fc[a]*flatten[b];
            }
        }
        /*Flatten backward*/
        float grad_flatten[k*mph*mpw];
        for(int b = 0;b < k*mph*mpw;b++){
            grad_flatten[b] = 0;
            for(int a = 0;a < 10;a++){
                grad_flatten[b] += grad_fc[a]*weight[a][b];
            }
        }
        /*Maxpooling reset*/
        n = 0;
        float grad_maxpool[k][mph][mpw];
        for(int a = 0;a < k;a++){
            for(int i = 0;i < mph;i++){
                for(int j = 0;j < mpw;j++){
                    grad_maxpool[a][i][j] = grad_flatten[n];
                    n++;
                }
            }
        }
        /*Maxpooling backward*/
        float grad_relued[k][h-kh+1][w-kw+1];
        for(int a = 0;a < k;a++){
            for(int i = 0;i < h-kh+1;i++){
                for(int j = 0;j < w-kw+1;j++){
                    grad_relued[a][i][j] = 0;
                }
            }
            maxpoolize_backward(grad_relued[a], grad_maxpool[a], maxpool_mask[a]);
        }
        /*ReLU backward*/
        float grad_conv[k][h-kh+1][w-kw+1];
        for(int a = 0;a < k;a++){
            relu_backward(conved[a], grad_relued[a], grad_conv[a]);
        }
        /*Kernel backward*/
        float grad_kernel[k][kh][kw];
        for(int a = 0;a < k;a++){
            for(int y = 0;y < kh;y++){
                for(int x = 0;x < kw;x++){
                    grad_kernel[a][y][x] = 0;
                }
            }
            for(int i = 0;i < h-kh+1;i++){
                for(int j = 0;j < w-kw+1;j++){
                    for(int y = 0;y < kh;y++){
                        for(int x = 0;x < kw;x++){
                            grad_kernel[a][y][x] += grad_conv[a][i][j]*origin[i+y][j+x];
                        }
                    }
                }
            }
        }
        /*Machine learning*/
        const float lr = 0.005;

        for(int a = 0;a < 10;a++){
            for(int b = 0;b < k*mph*mpw;b++){
                /*Weight update*/
                weight[a][b] = weight[a][b] - lr * grad_weight[a][b];
            }
            /*Bias update*/
            bias[a] = bias[a] - lr * grad_fc[a];
        }
        /*Kernel update*/
        for(int a = 0;a < k;a++){
            for(int y = 0;y < kh;y++){
                for(int x = 0;x < kw;x++){
                    kernels[a][y][x] = kernels[a][y][x] - lr * grad_kernel[a][y][x];
                }
            }
        }

        /*Saving*/
        save(kernels, weight, bias);
    }
    return 0;
}