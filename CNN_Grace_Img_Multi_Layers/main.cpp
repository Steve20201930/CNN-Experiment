#include <iostream>
#include <fstream>
#include <random>
#include <unistd.h>
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
using namespace std;

const int layers = 3;
const int h = 28, w = 28;
const int k = 64, kh = 4, kw = 4;
const int mph = 4, mpw = 4; //The value must be checked manually by controller
bool manual = 0; //Switch controller
int num = 50000;
int epoch = 200000;
int lenth = (k > 20) ? 20 : k; //Numbers of showing Conv in ASCII

void input(float (&origin)[h][w], bool &con){
    int m;
    cin >> m;
    string str_path = "CNNtraining/mnist/" + to_string(m) + ".jpg";
    int width, height, channels;
    
    unsigned char* image=stbi_load(str_path.c_str(), &width, &height, &channels,0);
    if(image==nullptr){
        cerr<<"ERROR to open the image"<<endl;
        con = false;
        return;
    }
    cout <<"ImageInfo - "<<width<<'x'<<height<<'<'<<channels<<'>'<<endl;

    if(channels>1){
        for(int i = 0;i < height;i++){
            for(int j = 0;j < width;j++){
                int idx = (i*width+j)*channels;
                unsigned char r = image[idx];
                unsigned char g = image[idx+1];
                unsigned char b = image[idx+2];

                float gray = 0.299f*r + 0.587f*g + 0.114f * b;

                origin[i][j] = gray / 255.0f;
            }
        }
    }else if(channels == 1){
        for(int i = 0;i < height;i++){
            for(int j = 0;j < width;j++){
                origin[i][j] = image[i*width+j] / 255.0f;
            }
        }
    }
    stbi_image_free(image);
}

void auto_input(float (&origin)[h][w], int &ans, int m, bool &con){
    string str_path = "CNNtraining/mnistm/" + to_string(m) + ".jpg";
    string str_label = "CNNtraining/trainingset_label.txt";
    int width, height, channels;

    unsigned char* image=stbi_load(str_path.c_str(), &width, &height, &channels,0);
    if(image==nullptr){
        cerr<<"ERROR to open the image"<<endl;
        con = false;
        return ;
    }
    // cout <<"ImageInfo - "<<width<<'x'<<height<<'<'<<channels<<'>'<<endl;

    if(channels>1){
        for(int i = 0;i < height;i++){
            for(int j = 0;j < width;j++){
                int idx = (i*width+j)*channels;
                unsigned char r = image[idx];
                unsigned char g = image[idx+1];
                unsigned char b = image[idx+2];

                float gray = 0.299f*r + 0.587f*g + 0.114f * b;

                origin[i][j] = gray / 255.0f;
            }
        }
    }else if(channels == 1){
        for(int i = 0;i < height;i++){
            for(int j = 0;j < width;j++){
                origin[i][j] = image[i*width+j] / 255.0f;
            }
        }
    }
    stbi_image_free(image);
    
    ifstream label(str_label);
    if(!label){
        cerr << "ERROR to open the label file" << endl;
        con = false;
        return;
    }
    string line;
    int idx = 0;
    while(getline(label, line)){
        ans = stoi(line);
        if(idx == m){
            break;
        }
        idx++;
    }
    label.close();
}
void load_image(float (&origin)[h][w], bool &con){
    string m;
    cin >> m;
    string str_path = "CNNtraining/mnistm/" + m + ".jpg";
    int width, height, channels;
    unsigned char* image=stbi_load(str_path.c_str(), &width, &height, &channels,0);
    if(image==nullptr){
        cerr<<"ERROR to open the image"<<endl;
        con = false;
        return ;
    }

    float img[height][width];
    if(channels>1){
        for(int i = 0;i < height;i++){
            for(int j = 0;j < width;j++){
                int idx = (i*width+j)*channels;
                unsigned char r = image[idx];
                unsigned char g = image[idx+1];
                unsigned char b = image[idx+2];

                float gray = 0.299f*r + 0.587f*g + 0.114f * b;

                img[i][j] = gray / 255.0f;
            }
        }
    }else if(channels == 1){
        for(int i = 0;i < height;i++){
            for(int j = 0;j < width;j++){
                img[i][j] = image[i*width+j] / 255.0f;
            }
        }
    }

    while(width/2 >= w || height/2 >= h){
        int wD2 = width/2;
        int hD2 = height/2;
        for(int i = 0;i < hD2;i++){
            for(int j = 0;j < wD2;j++){
                float avg = (img[i*2][j*2] + img[i*2+1][j*2] + img[i*2][j*2+1] + img[i*2+1][j*2+1])/4;
                img[i][j] = avg;
            }
        }
        width = width / 2;
        height = height / 2;
    }

    for(int i = 0;i < h;i++){
        int y0 = i*height/h, y1 = (i+1)*height/h;
        if(y1 <= y0)y1 = y0 + 1;
        for(int j = 0;j < w;j++){
            int x0 = j*width/w, x1 = (j+1)*width/w;
            if(x1 <= x0)x1 = x0 + 1;

            float s = 0;
            int cnt = 0;
            for(int y = y0;y < y1;y++){
                for(int x = x0;x < x1;x++){
                    s += img[y][x];
                    cnt++;
                }
            }
            origin[i][j] = s/cnt;
        }
    }

    stbi_image_free(image);
}
float buf_kernel[layers*k*k*kh*kw];
float buf_weight[10*k*mph*mpw];
float buf_bias[10];
void infile_save(float (&kernels)[layers][k][k][kh][kw], float (&weight)[10][k*mph*mpw], float (&bias)[10]){
    float *p1 = &kernels[0][0][0][0][0];
    float *p2 = &weight[0][0];
    float *p3 = &bias[0];

    for(long i = 0;i < layers*k*k*kh*kw;i++) buf_kernel[i] = p1[i];
    for(long i = 0;i < 10*k*mph*mpw;i++) buf_weight[i] = p2[i];
    for(long i = 0;i < 10;i++) buf_bias[i] = p3[i];
}
void infile_read(float (&kernels)[layers][k][k][kh][kw], float (&weight)[10][k*mph*mpw], float (&bias)[10]){
    float *p1 = &kernels[0][0][0][0][0];
    float *p2 = &weight[0][0];
    float *p3 = &bias[0];

    for(long i = 0;i < layers*k*k*kh*kw;i++) p1[i] = buf_kernel[i];
    for(long i = 0;i < 10*k*mph*mpw;i++) p2[i] = buf_weight[i];
    for(long i = 0;i < 10;i++) p3[i] = buf_bias[i];
}

float ReLU(float x){
    return x > 0 ? x : 0.0f;
}

void convlize(float (&origin)[h][w], float (&kernel)[kh][kw], float (&conv)[h][w], float (&relued)[h][w], int l){
    for(int i = 0;i < h-(kh-1)*(l+1);i++){
        for(int j = 0;j < w-(kw-1)*(l+1);j++){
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

void convlize_multi(float (&origin)[k][h][w], float (&kernel)[k][kh][kw], float (&conv)[h][w], float (&relued)[h][w], int l){
    for(int i = 0;i < h-(kh-1)*(l+1);i++){
        for(int j = 0;j < w-(kw-1)*(l+1);j++){
            float current=0;

            for(int c = 0;c < k;c++){
                for(int y = 0;y < kh;y++){
                    for(int x = 0;x < kw; x++){
                        current = current + kernel[c][y][x]*origin[c][i+y][j+x];
                    }
                }
            }
            conv[i][j]=current;
            relued[i][j]=ReLU(current);
        }
    }
}

void maxpoolize_backward(float (&grad_relued)[h][w], float (&grad_maxpool)[mph][mpw], bool (&maxpool_mask)[h][w]){
    int out_h = h-(kh-1)*layers, out_w = w-(kw-1)*layers;
    for(int i = 0;i < mph;i++){
        int y0 = i*out_h/mph, y1 = (i+1)*out_h/mph;
        
        for(int j = 0;j < mpw;j++){
            int x0 = j*out_w/mpw, x1 = (j+1)*out_w/mpw;
            for(int y = y0;y < y1;y++){
                for(int x = x0;x < x1;x++){
                    if (maxpool_mask[y][x] == true){
                        grad_relued[y][x] = grad_maxpool[i][j];
                    }
                }
            }
        }
    }
}
void maxpoolize(float (&relued)[h][w], float (&maxpool)[mph][mpw], bool (&maxpool_mask)[h][w]){
    int out_h = h-(kh-1)*layers, out_w = w-(kw-1)*layers;
    for(int i = 0;i < mph;i++){
        int y0 = i*out_h/mph, y1 = (i+1)*out_h/mph;

        for(int j = 0;j < mpw;j++){
            int x0 = j*out_w/mpw, x1 = (j+1)*out_w/mpw;
            float current= -1e9;
            int max_x = x0, max_y = y0;

            for(int y = y0;y < y1;y++){
                for(int x = x0;x < x1;x++){
                    maxpool_mask[y][x] = false;
                    
                    if (relued[y][x] >= current){
                        max_x = x;
                        max_y = y;
                    }
                    current = max(current,relued[y][x]);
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
void read(float (&kernels)[layers][k][k][kh][kw], float (&weight)[10][k*mph*mpw], float (&bias)[10]){
    ifstream file1("CNNtraining/database_kernel.txt");
    ifstream file2("CNNtraining/database_weight.txt");
    ifstream file3("CNNtraining/database_bias.txt");
    string get = "";
    float *ptr1 = &kernels[0][0][0][0][0];
    float *ptr2 = &weight[0][0];
    float *ptr3 = &bias[0];
    long a1 = 0;
    long a2 = 0;
    long a3 = 0;
    while(getline(file1,get) && a1 < layers*k*k*kh*kw){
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

void save(float (&kernels)[layers][k][k][kh][kw], float (&weight)[10][k*mph*mpw], float (&bias)[10]){
    ofstream file1("CNNtraining/database_kernel.txt");
    ofstream file2("CNNtraining/database_weight.txt");
    ofstream file3("CNNtraining/database_bias.txt");
    float *ptr1 = &kernels[0][0][0][0][0];
    float *ptr2 = &weight[0][0];
    float *ptr3 = &bias[0];

    for(int i = 0;i < layers*k*k*kh*kw;i++){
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
    ofstream file4("CNNtraining/Record.txt", ios::app);
    file4 << to_string(float(correct)/float(record)) <<endl;
    file4.close();
}
void softmaxlize_backward(float (&res)[10], int ans, float (&grad_fc)[10]){
    for(int i = 0;i < 10;i++){
        grad_fc[i] = res[i];
    }

    grad_fc[ans] = grad_fc[ans] - 1;
}
void relu_backward(float (&conv)[h][w], float (&grad_relued)[h][w], float(&grad_conv)[h][w]){
    for(int i = 0;i < h;i++){
        for(int j = 0;j < w;j++){
            if(conv[i][j]>0){
                grad_conv[i][j] = grad_relued[i][j];
            }else{
                grad_conv[i][j] = 0;
            }
        }
    }
}
char show(float x){
    char back;
    if(x > 0.5){
        back = '#';
    }else if(x > 0.3){
        back = '%';
    }else{
        back = '`';
    }
    return back;
}

int main()
{
    int record = 500;
    int correct = 0;
    int r = 0;
    random_device rd;
    mt19937 gen(rd());
    uniform_int_distribution<int> mgen(0, num-1);
    
    for(int e = 1;e <= epoch;e++){
        float origin[h][w];
        int ans = 0;
        float kernels[layers][k][k][kh][kw];
        float conved[layers][k][h][w];
        float relued[layers][k][h][w];
        float maxpool[k][mph][mpw];
        bool maxpool_mask[k][h][w];
        float flatten[k*mph*mpw];
        float weight[10][k*mph*mpw];
        float fc[10];
        float res[10];
        float bias[10];
        float loss;

        /*Input*/
        bool con = true;
        if(manual){
            // input(origin, con);
            load_image(origin, con);
        }else{
            int m = mgen(gen);
            auto_input(origin, ans, m, con);
        }
        
        if(e == 1){
            read(kernels, weight, bias);
        }else{
            infile_read(kernels, weight, bias);
        }
        if(!con)continue;

        /*CONV+ReLU*/
        for(int i = 0;i < k;i++){
            convlize(origin, kernels[0][0][i], conved[0][i], relued[0][i], 0);
        }
        for(int l = 1;l < layers;l++){
            for(int i = 0;i < k;i++){
                convlize_multi(relued[l-1], kernels[l][i], conved[l][i], relued[l][i], l);
            }
        }
        /*Max Pooling*/
        for(int i = 0;i < k;i++){
            maxpoolize(relued[layers-1][i], maxpool[i], maxpool_mask[i]);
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
        for(int l = 1;l <= layers;l++){
            for(int i = 0;i < h-(kh-1)*l;i+=3){
                for(int ci = 0;ci < lenth;ci++){
                    for(int j = 0;j < w-(kw-1)*l;j+=3){
                        cout <<show(relued[0][ci][i][j]);
                    }
                    cout <<' ';
                }
                cout << endl;
            }
        }

        for(int a = 0;a < 10;a++){
            cout << a << ':' << setprecision(6) << res[a] <<endl;
            if(res[a] > result){
                final = a;
                result = res[a];
            }
        }
        cout << '[' << final << ']';
        if(!manual) cout <<'<' << ans << "> " << (float)correct * 100 / (float)(e % record) << "% " << 'L' << layers << 'K' << k<<endl;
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
        /*Maxpooling backward*/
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
        float grad_relued[layers][k][h][w];
        for(int a = 0;a < k;a++){
            for(int l = 0;l < layers;l++){
                for(int i = 0;i < h;i++){
                    for(int j = 0;j < w;j++){
                        grad_relued[l][a][i][j] = 0;
                    }
                }
            }
        }
        for(int a = 0;a < k;a++){
            maxpoolize_backward(grad_relued[layers-1][a], grad_maxpool[a], maxpool_mask[a]);
        }

        /*ReLU+Conv backward*/
        float grad_conv[layers][k][h][w];
        float grad_kernel[layers][k][k][kh][kw];
        for(int l = 0;l < layers;l++){
            for(int c = 0;c < k;c++){
                for(int i = 0;i < h;i++){
                    for(int j = 0;j < w;j++){
                        grad_conv[l][c][i][j] = 0.0f;
                    }
                }
                for(int ci = 0;ci < k;ci++){
                    for(int i = 0;i < kh;i++){
                        for(int j = 0;j < kw;j++){
                            grad_kernel[l][ci][c][i][j] = 0.0f;
                        }
                    }
                }
            }
        }
        for(int l = layers-1;l >= 1;l--){
            /*ReLU backward*/
            for(int i = 0;i < k;i++){
                relu_backward(conved[l][i], grad_relued[l][i], grad_conv[l][i]);
            }
            /*Kernels backward*/
            for(int c = 0;c < k;c++){
                for(int ci = 0;ci < k;ci++){
                    for(int i = 0;i < h-(kh-1)*(l+1);i++){
                        for(int j = 0;j < w-(kw-1)*(l+1);j++){
                            for(int y = 0;y < kh;y++){
                                for(int x = 0;x < kw;x++){
                                    grad_kernel[l][c][ci][y][x] += grad_conv[l][c][i][j] * relued[l-1][ci][i+y][j+x];
                                }
                            }
                        }
                    }
                }
            }
            /*Conv backward*/
            for(int c = 0;c < k;c++){
                for(int ci = 0;ci < k;ci++){
                    for(int p = 0;p < h-(kh-1)*l;p++){
                        for(int q = 0;q < w-(kw-1)*l;q++){
                            for(int y = 0;y < kh;y++){
                                for(int x = 0;x < kw;x++){
                                    int i = p - y;
                                    int j = q - x;
                                    if(i >= 0 && i < h-(kh-1)*(l+1) && j>= 0 && j < w-(kw-1)*(l+1)){
                                        grad_relued[l-1][ci][p][q] += grad_conv[l][c][i][j] * kernels[l][c][ci][y][x];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        
        /*Original Conv+Kernel backward*/
        for(int i = 0;i < k;i++){
            relu_backward(conved[0][i], grad_relued[0][i], grad_conv[0][i]);
        }
        for(int a = 0;a < k;a++){
            for(int i = 0;i < h-kh+1;i++){
                for(int j = 0;j < w-kw+1;j++){
                    for(int y = 0;y < kh;y++){
                        for(int x = 0;x < kw;x++){
                            grad_kernel[0][0][a][y][x] += grad_conv[0][a][i][j]*origin[i+y][j+x];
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
        for(int l = 0;l < layers;l++){
            for(int c = 0;c < k;c++){
                for(int ci = 0;ci < k;ci++){
                    for(int y = 0;y < kh;y++){
                        for(int x = 0;x < kw;x++){
                            kernels[l][ci][c][y][x] = kernels[l][ci][c][y][x] - lr * grad_kernel[l][ci][c][y][x];
                        }
                    }
                }
            }
        }

        /*Saving*/
        infile_save(kernels, weight, bias);

        /*Rate record*/
        r++;
        if (r == record){
            save(kernels, weight, bias);
            save_record(correct, record);
            correct = 0;
            r = 0;
        }
    }
    return 0;
}
